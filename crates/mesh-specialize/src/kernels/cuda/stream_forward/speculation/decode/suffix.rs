use super::{Engines, HostCache};
use crate::kernels::cuda::{
    driver::Buffer,
    resident_mtp,
    resident_native_mtp_forward::{ChainCompletion, TokenChain, drain_chain_context},
};
use crate::kernels::cuda::{native_draft_graph::DraftGraph, resident_speculation::Draft};
use anyhow::{Result, ensure};

trait SuffixDraft {
    fn start(&mut self, seed: u32) -> Result<()>;
    fn recurse(&mut self) -> Result<()>;
    fn recurse_steps(&mut self, count: usize) -> Result<()> {
        for _ in 0..count {
            self.recurse()?;
        }
        Ok(())
    }
    fn read(&mut self, count: usize) -> Result<Vec<u32>>;
}

fn propose(seed: u32, count: usize, draft: &mut impl SuffixDraft) -> Result<Vec<u32>> {
    ensure!(
        (1..=4).contains(&count),
        "host-seeded proposal count must be 1..=4"
    );
    let mut proposals = Vec::with_capacity(count);
    proposals.push(seed);
    if count == 1 {
        return Ok(proposals);
    }
    enqueue_suffix(seed, count, draft)?;
    let suffix = draft.read(count - 1)?;
    ensure!(
        suffix.len() == count - 1,
        "device suffix length differs from proposal count"
    );
    proposals.extend(suffix);
    Ok(proposals)
}

/// Enqueue the `count - 1` suffix proposals without reading them.
fn enqueue_suffix(seed: u32, count: usize, draft: &mut impl SuffixDraft) -> Result<()> {
    ensure!(
        (2..=4).contains(&count),
        "device suffix proposal count must be 2..=4"
    );
    draft.start(seed)?;
    draft.recurse_steps(count - 2)
}

struct NativeSuffix<'run, 'a, 'm, 'w, 'dw, 'ctx> {
    engines: &'run Engines<'a, 'm, 'w, 'dw, 'ctx>,
    session: &'run mut resident_mtp::Session<'ctx>,
    chain: &'run mut TokenChain<'ctx>,
    cached: &'run Buffer<'ctx>,
    scratch: Vec<Buffer<'ctx>>,
    graph: Option<&'run mut DraftGraph<'m, 'a, 'ctx>>,
}

impl SuffixDraft for NativeSuffix<'_, '_, '_, '_, '_, '_> {
    fn start(&mut self, seed: u32) -> Result<()> {
        let (hidden, _) = self.engines.draft.forward_suffix_start(
            self.engines.context,
            self.engines.module,
            seed,
            self.cached,
            self.session,
            self.chain,
        )?;
        self.scratch.push(hidden);
        if let Some(graph) = &mut self.graph {
            graph.begin_round(
                self.session.cursor.past(),
                self.scratch.last().unwrap_or(self.cached),
            )?;
        }
        Ok(())
    }

    fn recurse(&mut self) -> Result<()> {
        if let Some(graph) = &mut self.graph {
            let Draft::Native(model) = &self.engines.draft else {
                anyhow::bail!("draft graph requires native MTP");
            };
            return graph.recurse(model, self.session, self.chain);
        }
        let hidden = self.scratch.last().unwrap_or(self.cached);
        let (hidden, _) = self.engines.draft.forward_chained(
            self.engines.context,
            self.engines.module,
            hidden,
            self.session,
            self.chain,
        )?;
        self.scratch.push(hidden);
        Ok(())
    }

    fn read(&mut self, count: usize) -> Result<Vec<u32>> {
        if let Some(graph) = &self.graph {
            graph.finish_round()?;
        }
        self.engines.draft.read_chain(self.chain, count)
    }

    fn recurse_steps(&mut self, count: usize) -> Result<()> {
        if count > 0
            && let Some(graph) = &mut self.graph
        {
            let Draft::Native(model) = &self.engines.draft else {
                anyhow::bail!("draft graph requires native MTP");
            };
            return graph.recurse_steps(model, self.session, self.chain, count);
        }
        for _ in 0..count {
            self.recurse()?;
        }
        Ok(())
    }
}

impl<'a, 'm, 'ctx> Engines<'a, 'm, '_, '_, 'ctx> {
    pub(super) fn propose_suffix(
        &self,
        session: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'ctx>,
        cache: &HostCache<'ctx>,
        count: usize,
        graph: Option<&mut DraftGraph<'m, 'a, 'ctx>>,
    ) -> Result<Vec<u32>> {
        chain.validate_suffix_round(count)?;
        let base = session.cursor.past();
        let mut draft = NativeSuffix {
            engines: self,
            session,
            chain,
            cached: &cache.last_hidden,
            scratch: Vec::with_capacity(count - 1),
            graph,
        };
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        let proposals = propose(cache.token, count, &mut draft)?;
        draft.session.cursor.rewind(base)?;
        completion.complete();
        Ok(proposals)
    }

    /// `propose_suffix` for `count >= 2` that leaves the suffix unread on the device.
    /// Graph writes are published to the legacy stream. The returned hidden rows are
    /// still read by enqueued draft work: keep them, under a whole-context drain
    /// guard, until the chain read completes the draft.
    pub(super) fn enqueue_suffix(
        &self,
        session: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'ctx>,
        cache: &HostCache<'ctx>,
        count: usize,
        graph: Option<&mut DraftGraph<'m, 'a, 'ctx>>,
    ) -> Result<Vec<Buffer<'ctx>>> {
        chain.validate_suffix_round(count)?;
        let base = session.cursor.past();
        let mut draft = NativeSuffix {
            engines: self,
            session,
            chain,
            cached: &cache.last_hidden,
            scratch: Vec::with_capacity(count - 1),
            graph,
        };
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        enqueue_suffix(cache.token, count, &mut draft)?;
        if let Some(graph) = &draft.graph {
            graph.finish_round()?;
        }
        draft.session.cursor.rewind(base)?;
        completion.complete();
        Ok(std::mem::take(&mut draft.scratch))
    }
}

#[cfg(test)]
mod tests;
