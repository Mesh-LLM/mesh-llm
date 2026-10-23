use super::{TokenChain, TokenMode, completion::drain_chain_context, progress::SlotPlan};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_embedding::Embedding,
    resident_mtp,
    resident_native_mtp_forward::Model,
};
use anyhow::{Result, bail, ensure};

mod reset;

/// Own both host-side routes until the seed or recursive forward returns.
/// Clearing these routes is not GPU completion; request owners remain guarded.
pub(in crate::kernels::cuda) struct ChainRoutes<'m, 'c, 'w, 'ctx, 'chain> {
    _reset: reset::RouteReset<'m, Embedding<'w, 'ctx>>,
    chain: &'c mut TokenChain<'chain>,
    plan: SlotPlan,
    completed: bool,
}

impl<'m, 'c, 'w, 'ctx, 'chain> ChainRoutes<'m, 'c, 'w, 'ctx, 'chain> {
    fn set(
        model: &'m Model<'w, 'ctx>,
        chain: &'c mut TokenChain<'chain>,
        plan: SlotPlan,
    ) -> Result<Self> {
        let slot = chain.slot(plan.output)?;
        let device_ids = plan
            .input
            .map(|previous| chain.slot(previous).map(|slot| slot.id))
            .transpose()?;
        Ok(Self {
            _reset: reset::RouteReset::install(&model.chain, &model.embedding, (slot, device_ids)),
            chain,
            plan,
            completed: false,
        })
    }

    pub(in crate::kernels::cuda) fn complete(mut self) {
        self.chain.progress.complete(self.plan);
        self.completed = true;
    }

    /// Checked predecessor ID and destination record, ID and status lanes.
    pub(in crate::kernels::cuda) fn recursive_addresses(&self, step: usize) -> Result<[u64; 4]> {
        let previous = self
            .plan
            .input
            .ok_or_else(|| anyhow::anyhow!("recursive route has no predecessor"))?;
        ensure!(
            step < self.plan.output - previous,
            "recursive span step exceeds reservation"
        );
        let input = self.chain.slot(previous + step)?;
        let output = self.chain.slot(previous + step + 1)?;
        Ok([input.id, output.record, output.id, output.flag])
    }
}

impl Drop for ChainRoutes<'_, '_, '_, '_, '_> {
    fn drop(&mut self) {
        if !self.completed {
            self.chain.progress.fail_route();
            if let Err(error) = drain_chain_context(self.chain.buffer.context()) {
                tracing::error!(error = %format!("{error:#}"), "native MTP route drain failed");
                std::process::exit(70);
            }
        }
    }
}

impl<'w, 'ctx> Model<'w, 'ctx> {
    pub(in crate::kernels::cuda) const fn token_mode(&self) -> TokenMode {
        self.token_mode
    }

    /// Request-owned slots for either a suffix or a seed-inclusive prefix.
    pub(in crate::kernels::cuda) fn token_chain<'a>(
        &self,
        context: &'a Context,
        capacity: usize,
    ) -> Result<TokenChain<'a>> {
        ensure!(
            self.token_mode.uses_chain(),
            "host token mode has no device chain"
        );
        self.validate_chain_context(context)?;
        TokenChain::new(context, capacity)
    }

    fn validate_chain_context(&self, context: &Context) -> Result<()> {
        ensure!(
            self.selector.is_some() && self.device_map.is_some(),
            "MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on requires device proposal selection"
        );
        // The selector is constructed from native.context() and never replaced.
        ensure!(
            std::ptr::eq(self.native.context(), context)
                && self
                    .device_map
                    .as_ref()
                    .is_some_and(|map| map.belongs_to(context)),
            "device token model belongs to another context"
        );
        Ok(())
    }

    /// Route the existing final head to slot 0 while every seed row still embeds
    /// its actual host token. The adapter keeps this guard around serial prefill.
    pub(in crate::kernels::cuda) fn route_chain_seed<'m, 'c, 'chain>(
        &'m self,
        context: &Context,
        chain: &'c mut TokenChain<'chain>,
    ) -> Result<ChainRoutes<'m, 'c, 'w, 'ctx, 'chain>> {
        let plan = match self.token_mode {
            TokenMode::DeviceSeed => chain.progress.seed(self.chain.get().is_some())?,
            TokenMode::Host | TokenMode::HostSeedDeviceSuffix => {
                bail!("teacher seed routing is disabled")
            }
        };
        self.validate_chain_context(context)?;
        ensure!(
            chain.belongs_to(context),
            "device token chain belongs to another context"
        );
        ChainRoutes::set(self, chain, plan)
    }

    pub(in crate::kernels::cuda) fn route_chain_suffix<'m, 'c, 'chain>(
        &'m self,
        context: &Context,
        chain: &'c mut TokenChain<'chain>,
    ) -> Result<ChainRoutes<'m, 'c, 'w, 'ctx, 'chain>> {
        let plan = match self.token_mode {
            TokenMode::HostSeedDeviceSuffix => {
                chain.progress.start_suffix(self.chain.get().is_some())?
            }
            TokenMode::Host | TokenMode::DeviceSeed => {
                bail!("host-seeded suffix routing is disabled")
            }
        };
        self.validate_chain_context(context)?;
        ensure!(
            chain.belongs_to(context),
            "device token chain belongs to another context"
        );
        ChainRoutes::set(self, chain, plan)
    }

    /// Embed the preceding device ID and append one proposal using the unchanged
    /// M=1 forward. The placeholder host token serves only the forward preflight.
    pub(in crate::kernels::cuda) fn forward_chained<'a>(
        &self,
        context: &'a Context,
        module: &Module<'_>,
        normalized_target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
        chain: &mut TokenChain<'_>,
    ) -> Result<(Buffer<'a>, usize)> {
        let routes = self.route_chain_recursive(context, chain)?;
        let output = self.forward(context, module, &[0], normalized_target_hidden, session)?;
        routes.complete();
        Ok((output.hidden, output.past))
    }

    /// Reserve a recursive transaction; dropping an unsubmitted route poisons and drains.
    pub(in crate::kernels::cuda) fn route_chain_recursive<'m, 'c, 'chain>(
        &'m self,
        context: &Context,
        chain: &'c mut TokenChain<'chain>,
    ) -> Result<ChainRoutes<'m, 'c, 'w, 'ctx, 'chain>> {
        let plan = chain.progress.recursive(self.chain.get().is_some())?;
        self.validate_chain_context(context)?;
        ensure!(
            chain.belongs_to(context),
            "device token chain belongs to another context"
        );
        ChainRoutes::set(self, chain, plan)
    }

    /// One guard owns every slot written by a single recursive graph launch.
    pub(in crate::kernels::cuda) fn route_chain_recursive_span<'m, 'c, 'chain>(
        &'m self,
        context: &Context,
        chain: &'c mut TokenChain<'chain>,
        count: usize,
    ) -> Result<ChainRoutes<'m, 'c, 'w, 'ctx, 'chain>> {
        let plan = chain
            .progress
            .recursive_span(self.chain.get().is_some(), count)?;
        self.validate_chain_context(context)?;
        ensure!(
            chain.belongs_to(context),
            "device token chain belongs to another context"
        );
        ChainRoutes::set(self, chain, plan)
    }

    /// Read exactly the produced prefix once. Only a fully validated generation
    /// authorizes reuse; stale slots beyond the prefix stay unread.
    pub(in crate::kernels::cuda) fn read_chain(
        &self,
        chain: &mut TokenChain<'_>,
        count: usize,
    ) -> Result<Vec<u32>> {
        self.validate_chain_context(chain.buffer.context())?;
        chain.progress.validate_read(count)?;
        let bytes = chain.read(count)?;
        let map = &self.native.views().proposal_tokens;
        chain
            .progress
            .decode(&bytes, count, |row| map.target_id(row).map(|id| id.value()))
    }
}
