//! Mixed suffix widths exercise cached one/two-step graphs and stale-slot reuse.
use super::{Comparison, DraftGraph, HIDDEN, ROUNDS, Session, bytes};
use crate::kernels::cuda::{
    driver::Buffer,
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

impl<'ctx> Comparison<'_, '_, 'ctx> {
    pub(super) fn single_launch_rounds(
        &self,
        base: &Session<'ctx>,
        mut seed: u32,
        initial_hidden: &Buffer<'_>,
    ) -> Result<Value> {
        let mut eager = base.fork(self.context)?;
        let mut candidate = base.fork(self.context)?;
        let mut eager_chain = self.model.token_chain(self.context, 4)?;
        let mut graph_chain = self.model.token_chain(self.context, 4)?;
        let mut hidden = Buffer::new(self.context, HIDDEN * 2)?;
        hidden.copy_from_at(0, initial_hidden, 0, HIDDEN * 2)?;
        let mut graph = DraftGraph::new(
            self.context,
            self.module,
            self.model,
            self.config,
            &candidate,
        )?;
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        let mut reports = Vec::new();
        for round in 0..ROUNDS * 3 {
            // Long -> short -> intermediate repeatedly reuses the same slots.
            let count = [4, 2, 3][round % 3];
            let past = eager.cursor.past();
            ensure!(
                candidate.cursor.past() == past,
                "single-launch cursor mismatch"
            );
            eager_chain.validate_suffix_round(count)?;
            graph_chain.validate_suffix_round(count)?;
            let eager_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut eager_chain)?;
                let output =
                    self.model
                        .forward(self.context, self.module, &[seed], &hidden, &mut eager)?;
                route.complete();
                output.hidden
            };
            let graph_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut graph_chain)?;
                let output = self.model.forward(
                    self.context,
                    self.module,
                    &[seed],
                    &hidden,
                    &mut candidate,
                )?;
                route.complete();
                output.hidden
            };
            let start_equal = bytes(&eager_start)? == bytes(&graph_start)?;
            graph.begin_round(candidate.cursor.past(), &graph_start)?;
            let mut previous = eager_start;
            for _ in 2..count {
                let (next, _) = self.model.forward_chained(
                    self.context,
                    self.module,
                    &previous,
                    &mut eager,
                    &mut eager_chain,
                )?;
                // The eager reference's input stays live through completion,
                // including when the allocation pool is enabled.
                self.context.synchronize()?;
                previous = next;
            }
            let replays_before = graph.replays;
            if count > 2 {
                graph.recurse_steps(self.model, &mut candidate, &mut graph_chain, count - 2)?;
            }
            graph.finish_round()?;
            let eager_tokens = self.model.read_chain(&mut eager_chain, count - 1)?;
            let graph_tokens = self.model.read_chain(&mut graph_chain, count - 1)?;
            let final_hidden = if count > 2 {
                graph.program.buffer("hidden")?
            } else {
                &graph_start
            };
            let hidden_equal = bytes(&previous)? == bytes(final_hidden)?;
            let mut cache_equal = true;
            for region in &eager.state.layout().regions {
                let length =
                    usize::try_from(region.length)? / eager.cursor.capacity() * eager.cursor.past();
                let mut left = vec![0; length];
                let mut right = vec![0; length];
                eager.state.read_region_at(&region.name, 0, &mut left)?;
                candidate
                    .state
                    .read_region_at(&region.name, 0, &mut right)?;
                cache_equal &= left == right;
            }
            let launches = graph.replays - replays_before;
            let passed = start_equal
                && hidden_equal
                && cache_equal
                && eager_tokens == graph_tokens
                && launches == usize::from(count > 2);
            reports.push(json!({"round": round, "count": count, "past": past,
                "start_hidden_equal": start_equal, "hidden_equal": hidden_equal,
                "cache_equal": cache_equal, "tokens_equal": eager_tokens == graph_tokens,
                "eager_tokens": eager_tokens, "graph_tokens": graph_tokens,
                "graph_launches": launches, "all_passed": passed}));
            eager.cursor.rewind(past)?;
            candidate.cursor.rewind(past)?;
            let left =
                self.model
                    .forward(self.context, self.module, &[seed], &hidden, &mut eager)?;
            let right =
                self.model
                    .forward(self.context, self.module, &[seed], &hidden, &mut candidate)?;
            ensure!(
                left.token == right.token && bytes(&left.hidden)? == bytes(&right.hidden)?,
                "single-launch teacher states diverged after rewind"
            );
            seed = left.token;
            hidden = left.hidden;
        }
        completion.complete();
        Ok(
            json!({"all_passed": reports.iter().all(|r| r["all_passed"] == true)
            && graph.captures == 2 && graph.replays == ROUNDS * 2,
            "captures": graph.captures, "replays": graph.replays, "rounds": reports}),
        )
    }
}
