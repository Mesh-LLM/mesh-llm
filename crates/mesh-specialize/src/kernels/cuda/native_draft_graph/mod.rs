//! Request-scoped, rows-one native draft graph.
mod attention;
mod capture;
pub(in crate::kernels) mod check;
mod output;
mod program;
mod stem;

use super::{
    driver::{
        Buffer, Context, Module,
        graph::{GraphExec, Stream, ordering::LegacyOrdering},
    },
    resident_mtp::Session,
    resident_native_mtp_forward::{GraphBindings, Model, TokenChain, drain_chain_context},
};
use crate::kernels::{
    DecoderConfig,
    attention_profile::{self, Profile},
    mtp_draft_graph,
};
use anyhow::{Result, ensure};
use program::Program;

const HIDDEN: usize = 5120;

pub(super) fn packed_small_ops() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("MESH_SPECIALIZE_MTP_SMALL").as_deref(),
            Ok("off")
        )
    })
}

/// The caller retains the session and token chain until this owner is destroyed.
/// Executables drop before intermediate buffers; Drop drains both streams on error.
pub(in crate::kernels::cuda) struct DraftGraph<'m, 'w, 'ctx> {
    executables: [Option<capture::CapturedSuffix<'ctx>>; 3],
    program: Program<'m, 'ctx>,
    stream: Stream<'ctx>,
    ordering: LegacyOrdering<'ctx>,
    context: &'ctx Context,
    _bindings: GraphBindings<'w, 'ctx>,
    state_extent: (u64, usize),
    round_past: usize,
    step: usize,
    pub(super) captures: usize,
    pub(super) replays: usize,
}

impl<'m, 'w, 'ctx> DraftGraph<'m, 'w, 'ctx> {
    pub(in crate::kernels::cuda) fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        model: &'w Model<'_, 'ctx>,
        config: &DecoderConfig,
        session: &Session<'ctx>,
    ) -> Result<Self> {
        let bindings = model.graph_bindings(context)?;
        mtp_draft_graph::prerequisites(
            true,
            true,
            attention_profile::current()? == Profile::SplitDecode,
        )?;
        ensure!(
            module.belongs_to(context)
                && session.state.belongs_to(context)
                && session.state.layout() == bindings.layout
                && session.cursor.capacity() == bindings.capacity,
            "draft graph session context or layout mismatch"
        );
        let stream = Stream::new(context)?;
        let ordering = LegacyOrdering::new(context)?;
        let mut program = Program::new(module)?;
        for (name, bytes) in [
            ("token", 4),
            ("past", 4),
            ("positions", 8),
            ("input", HIDDEN * 2),
            ("hidden", HIDDEN * 2),
            ("record", 16),
            ("result_id", 4),
            ("result_flag", 4),
        ] {
            program.allocate(context, name, bytes)?;
        }
        stem::build(&mut program, context, &bindings, &config.embedding_table)?;
        attention::build(&mut program, context, &bindings, &session.state)?;
        output::build(&mut program, context, &bindings)?;
        Ok(Self {
            executables: [None, None, None],
            program,
            stream,
            ordering,
            context,
            _bindings: bindings,
            state_extent: session.state.extent(),
            round_past: 0,
            step: 0,
            captures: 0,
            replays: 0,
        })
    }

    /// Order legacy seed work before the independent replay stream, once per suffix.
    pub(in crate::kernels::cuda) fn begin_round(
        &mut self,
        past: usize,
        hidden: &Buffer<'_>,
    ) -> Result<()> {
        ensure!(
            hidden.belongs_to(self.context) && hidden.len() == HIDDEN * 2,
            "draft graph seed hidden mismatch"
        );
        let words = [
            u32::try_from(past)?,
            u32::try_from(
                past.checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("draft past overflow"))?,
            )?,
        ];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        // Positions originate in the host cursor. Record after the upload so the
        // graph also waits for any staged H2D transfer on the legacy stream.
        self.program.buffer("positions")?.upload(&bytes)?;
        self.ordering.wait_for_legacy(&self.stream)?;
        // SAFETY: The event orders the legacy seed before this copy. NativeSuffix
        // retains it through the blocking chain read (or whole-context error drain).
        // The destination is graph-owned.
        unsafe {
            self.stream.enter()?.copy_device(
                self.program.pointer("input")?,
                hidden.pointer(),
                HIDDEN * 2,
            )?;
        }
        self.step = 0;
        self.round_past = past;
        Ok(())
    }

    pub(in crate::kernels::cuda) fn recurse(
        &mut self,
        model: &Model<'_, '_>,
        session: &mut Session<'ctx>,
        chain: &mut TokenChain<'ctx>,
    ) -> Result<()> {
        self.recurse_steps(model, session, chain, 1)
    }

    /// Submit the complete recursive suffix with one launch and one transaction.
    pub(in crate::kernels::cuda) fn recurse_steps(
        &mut self,
        model: &Model<'_, '_>,
        session: &mut Session<'ctx>,
        chain: &mut TokenChain<'ctx>,
        count: usize,
    ) -> Result<()> {
        ensure!(
            (1..=2).contains(&count)
                && self.step + count <= 2
                && session.state.extent() == self.state_extent
                && session.cursor.past() == self.round_past + self.step,
            "draft graph recursion count or session binding mismatch"
        );
        let routes = model.route_chain_recursive_span(self.context, chain, count)?;
        let mut addresses = [[0; 4]; 2];
        for (step, address) in addresses.iter_mut().take(count).enumerate() {
            *address = routes.recursive_addresses(step)?;
        }
        let transaction = session.cursor.begin(count)?;
        self.replay(&addresses[..count])?;
        transaction.commit();
        routes.complete();
        self.step += count;
        self.replays += 1;
        Ok(())
    }

    /// Publish graph writes to the legacy stream; read_chain's blocking D2H
    /// completes them before the caller releases any round-owned buffers.
    pub(in crate::kernels::cuda) fn finish_round(&self) -> Result<()> {
        self.ordering.release_to_legacy(&self.stream)
    }
}

impl Drop for DraftGraph<'_, '_, '_> {
    fn drop(&mut self) {
        if let Err(error) = drain_chain_context(self.context) {
            tracing::error!(error = %format!("{error:#}"), "draft graph drain failed");
            std::process::exit(70);
        }
    }
}
