use super::*;
use crate::{
    engine::executor::{Decision, SerialBackend},
    kernels::cuda::{launch_profile, resident_model::Session},
};
use std::task::Poll;

pub(super) struct Work {
    pub tokens: Vec<u32>,
    pub outputs: usize,
    /// Split execution: restore/prefill in submit, retire the restored cache entry
    /// on the first poll (reported Pending), decode on the next poll.
    pub retire_while_pending: bool,
}

impl Work {
    pub fn new(tokens: &[u32], outputs: usize) -> Self {
        Self {
            tokens: tokens.to_vec(),
            outputs,
            retire_while_pending: false,
        }
    }

    pub fn retiring(tokens: &[u32], outputs: usize) -> Self {
        Self {
            retire_while_pending: true,
            ..Self::new(tokens, outputs)
        }
    }
}

pub(super) struct Backend<'a, 'm, 'w, 'ctx> {
    pub stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub config: &'a crate::kernels::DecoderConfig,
    pub cache: CachedPrefill<'ctx>,
}

/// A request whose prompt owner exists but whose decode has not run.
pub(super) struct Prefilled<'ctx> {
    session: Session<'ctx>,
    first: u32,
    before: Value,
    after: Value,
    ttft: f64,
    first_kernel: Value,
    retirement: Option<Value>,
}

pub(super) enum Handle<'ctx> {
    Complete(Option<Value>),
    Prefilled(Box<Prefilled<'ctx>>),
}

fn counter(report: &Value, name: &str) -> Result<u64> {
    report[name]
        .as_u64()
        .ok_or_else(|| anyhow!("missing cache counter {name}"))
}

fn prefill<'ctx>(backend: &mut Backend<'_, '_, '_, 'ctx>, work: &Work) -> Result<Prefilled<'ctx>> {
    let start = Instant::now();
    let before = backend.cache.report();
    let (session, first) = backend
        .cache
        .forward(backend.stream, backend.config, &work.tokens)?;
    let ttft = start.elapsed().as_secs_f64();
    let after = backend.cache.report();
    Ok(Prefilled {
        session,
        first,
        before,
        after,
        ttft,
        first_kernel: Value::Null,
        retirement: None,
    })
}

fn decode(
    backend: &Backend<'_, '_, '_, '_>,
    work: &Work,
    prefilled: Prefilled<'_>,
) -> Result<Value> {
    let Prefilled {
        mut session,
        first,
        before,
        after,
        ttft,
        ..
    } = prefilled;
    let mut generated = vec![first];
    let mut token = first;
    for _ in 1..work.outputs {
        token = backend.stream.forward(&[token], &mut session, false)?.token;
        generated.push(token);
    }
    let retired = backend.stream.retire_boundary_readers()?;
    backend.stream.context.synchronize()?;
    let reused =
        counter(&after, "restored_prompt_tokens")? - counter(&before, "restored_prompt_tokens")?;
    let computed =
        counter(&after, "computed_prompt_tokens")? - counter(&before, "computed_prompt_tokens")?;
    ensure!(
        usize::try_from(reused + computed)? == work.tokens.len(),
        "prefill accounting mismatch"
    );
    Ok(
        json!({"prompt_token_ids":work.tokens,"generated_token_ids":generated,
        "reused_prompt_tokens":reused,"computed_prefill_tokens":computed,"ttft_seconds":ttft,
        "identity_check":if reused > 0 { "matched-and-restored" } else { "no-restorable-match" },
        "evictions":counter(&after,"evictions")?-counter(&before,"evictions")?,
        "readers_after_retire":retired,"cache":after}),
    )
}

fn execute(backend: &mut Backend<'_, '_, '_, '_>, work: &Work) -> Result<Value> {
    let prefilled = prefill(backend, work)?;
    decode(backend, work, prefilled)
}

impl Backend<'_, '_, '_, '_> {
    /// Restore already copied every range and synchronized (prefix_checkpoint.rs
    /// restore_ranges), so dropping the entry here frees no memory a reader uses.
    fn retire_pending(&mut self, work: &Work, prefilled: &Prefilled<'_>) -> Result<Value> {
        let reused = counter(&prefilled.after, "restored_prompt_tokens")?
            - counter(&prefilled.before, "restored_prompt_tokens")?;
        let bytes_before = self.cache.report()["payload_bytes"].clone();
        let retired = self
            .cache
            .retire(&work.tokens[..usize::try_from(reused)?])?;
        Ok(
            json!({"retired_prefix_tokens":retired,"payload_bytes_before":bytes_before,
            "payload_bytes_after":self.cache.report()["payload_bytes"]}),
        )
    }
}

impl<'ctx> SerialBackend for Backend<'_, '_, '_, 'ctx> {
    type Work = Work;
    type Handle = Handle<'ctx>;
    type Output = Value;
    type Receipt = Decision;
    type Error = anyhow::Error;

    fn submit(&mut self, work: &mut Work) -> Result<Self::Handle> {
        let context = self.stream.context;
        if work.retire_while_pending {
            let (mut prefilled, first) =
                launch_profile::capture_first(context, || prefill(self, work))?;
            prefilled.first_kernel = first;
            return Ok(Handle::Prefilled(Box::new(prefilled)));
        }
        let (mut output, first) = launch_profile::capture_first(context, || execute(self, work))?;
        output["first_kernel"] = first;
        Ok(Handle::Complete(Some(output)))
    }
    fn poll(&mut self, work: &mut Work, handle: &mut Self::Handle) -> Result<Poll<Value>> {
        if let Handle::Prefilled(prefilled) = handle
            && prefilled.retirement.is_none()
        {
            prefilled.retirement = Some(self.retire_pending(work, prefilled)?);
            return Ok(Poll::Pending);
        }
        match std::mem::replace(handle, Handle::Complete(None)) {
            Handle::Complete(output) => {
                Ok(Poll::Ready(output.ok_or_else(|| {
                    anyhow!("sequence output already consumed")
                })?))
            }
            Handle::Prefilled(prefilled) => {
                let first_kernel = prefilled.first_kernel.clone();
                let retirement = prefilled.retirement.clone();
                let mut output = decode(self, work, *prefilled)?;
                output["first_kernel"] = first_kernel;
                output["retirement"] = json!(retirement);
                Ok(Poll::Ready(output))
            }
        }
    }
    fn finish(
        &mut self,
        _: &mut Work,
        _: &mut Self::Handle,
        _: &mut Value,
        decision: Decision,
    ) -> Result<Decision> {
        self.stream.context.synchronize()?;
        Ok(decision)
    }
    fn drain(&mut self) -> Result<()> {
        self.stream.retire_boundary_readers()?;
        self.stream.context.synchronize()
    }
}
