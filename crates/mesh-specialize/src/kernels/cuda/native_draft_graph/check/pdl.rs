//! Compare complete graph-owned planes and active cache bytes, PDL off vs enabled.
use super::{Comparison, DraftGraph, HIDDEN, ROUNDS, Session, bytes};
use crate::kernels::{cuda::driver::Buffer, pdl::Mode};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

impl Comparison<'_, '_, '_> {
    pub(super) fn pdl_rounds(
        &self,
        base: &Session<'_>,
        seed: u32,
        initial_hidden: &Buffer<'_>,
    ) -> Result<Value> {
        let mut left = base.fork(self.context)?;
        let mut right = base.fork(self.context)?;
        let mut left_chain = self.model.token_chain(self.context, 4)?;
        let mut right_chain = self.model.token_chain(self.context, 4)?;
        let mut control =
            DraftGraph::new(self.context, self.module, self.model, self.config, &left)?;
        let mut candidate =
            DraftGraph::new(self.context, self.module, self.model, self.config, &right)?;
        control.program.pdl = Mode::Off;
        candidate.program.pdl = Mode::Draft;
        // Equal poison defines unused scratch bytes too. No timing claim: every
        // completed step downloads every graph-owned buffer, including FP32 planes.
        for graph in [&control, &candidate] {
            for buffer in graph.program.buffers.values() {
                buffer.upload(&vec![0xa5; buffer.len()])?;
            }
        }
        let mut reports = Vec::new();
        for round in 0..ROUNDS {
            let past = left.cursor.past();
            left_chain.validate_suffix_round(4)?;
            right_chain.validate_suffix_round(4)?;
            let left_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut left_chain)?;
                let out = self.model.forward(
                    self.context,
                    self.module,
                    &[seed],
                    initial_hidden,
                    &mut left,
                )?;
                route.complete();
                out.hidden
            };
            let right_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut right_chain)?;
                let out = self.model.forward(
                    self.context,
                    self.module,
                    &[seed],
                    initial_hidden,
                    &mut right,
                )?;
                route.complete();
                out.hidden
            };
            ensure!(
                bytes(&left_start)? == bytes(&right_start)?,
                "PDL seed mismatch"
            );
            control.begin_round(left.cursor.past(), &left_start)?;
            candidate.begin_round(right.cursor.past(), &right_start)?;
            for step in 0..2 {
                control.recurse(self.model, &mut left, &mut left_chain)?;
                candidate.recurse(self.model, &mut right, &mut right_chain)?;
                control.finish_round()?;
                candidate.finish_round()?;
                self.context.synchronize()?;
                let mut buffers = Vec::new();
                for (name, buffer) in &control.program.buffers {
                    let expected = bytes(buffer)?;
                    let actual = bytes(candidate.program.buffer(name)?)?;
                    let mismatch = expected.iter().zip(&actual).position(|(a, b)| a != b);
                    buffers.push(json!({"name":name,"bytes":expected.len(),
                        "equal":expected.len() == actual.len() && mismatch.is_none(),
                        "first_mismatch_byte":mismatch}));
                }
                let mut cache_equal = true;
                for region in &left.state.layout().regions {
                    let length = usize::try_from(region.length)? / left.cursor.capacity()
                        * left.cursor.past();
                    let mut a = vec![0; length];
                    let mut b = vec![0; a.len()];
                    left.state.read_region_at(&region.name, 0, &mut a)?;
                    right.state.read_region_at(&region.name, 0, &mut b)?;
                    cache_equal &= a == b;
                }
                reports.push(json!({"round":round,"step":step,"buffers":buffers,
                    "cache_equal":cache_equal}));
            }
            ensure!(
                self.model.read_chain(&mut left_chain, 3)?
                    == self.model.read_chain(&mut right_chain, 3)?,
                "PDL proposal IDs differ"
            );
            // Keep prior prefix, advance teacher once, and exercise changed positions.
            left.cursor.rewind(past)?;
            right.cursor.rewind(past)?;
            self.model.forward(
                self.context,
                self.module,
                &[seed],
                initial_hidden,
                &mut left,
            )?;
            self.model.forward(
                self.context,
                self.module,
                &[seed],
                initial_hidden,
                &mut right,
            )?;
        }
        self.context.synchronize()?;
        let all_passed = reports.iter().all(|r| {
            r["cache_equal"] == true
                && r["buffers"]
                    .as_array()
                    .is_some_and(|b| b.iter().all(|v| v["equal"] == true))
        });
        Ok(
            json!({"all_passed":all_passed,"control":"off","candidate":"draft",
            "hidden_bytes_per_step":HIDDEN * 2,"rounds":reports,"timing_claim":false}),
        )
    }
}
