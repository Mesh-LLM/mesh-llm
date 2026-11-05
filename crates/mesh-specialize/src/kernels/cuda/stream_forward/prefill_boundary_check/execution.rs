//! Check-owned orchestration over the shared `Engines` API, never another prefill loop.
use super::{CheckContext, Engines};
use crate::kernels::prefill_boundary_check::host_timing::span;
use crate::kernels::prefill_boundary_check::{
    BoundaryCheckRequest, ChunkHead, Continuation, Failure, FailureReceipt, FailureSite, Path,
    RoundEvidence, Trial, compare,
};
use anyhow::{Context, Result, ensure};

struct HiddenArm {
    policy: ChunkHead,
    hidden: compare::Blob,
    plan: compare::ChunkPlan,
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    /// Opt-in, check-only proof that skipping the discarded non-final chunk head
    /// leaves every exported hidden byte unchanged. Both policies run in
    /// independent fresh engines and sessions; neither reads nor writes the
    /// process selector.
    pub(in crate::kernels::cuda) fn chunk_head_equivalence(
        &self,
        case: &BoundaryCheckRequest,
        sidecars: &std::path::Path,
    ) -> Result<serde_json::Value> {
        ensure!(
            case.tokens.len() <= self.config.capacity,
            "chunk-head equivalence prompt exceeds the configured target capacity"
        );
        let run = self.chunk_head_arm(case, sidecars, ChunkHead::Run)?;
        let skip = self.chunk_head_arm(case, sidecars, ChunkHead::Skip)?;
        compare::chunk_head_plans(&run.plan, &skip.plan)?;
        run.hidden
            .compare("chunk-head exported hidden", &skip.hidden)?;
        let run_digest = hidden_digest(&run.hidden)?;
        let skip_digest = hidden_digest(&skip.hidden)?;
        let first_rows = run
            .plan
            .chunks
            .iter()
            .map(|chunk| chunk.first)
            .collect::<Vec<_>>();
        let row_counts = run
            .plan
            .chunks
            .iter()
            .map(|chunk| chunk.rows)
            .collect::<Vec<_>>();
        Ok(serde_json::json!({
            "schema": "chunk-head-hidden-equivalence-v1",
            "env": crate::kernels::cuda::stream_forward::head_schedule::CHUNK_HEAD_EQUIVALENCE_ENV,
            "gate": "one gate inside this case; this sub-report does not assert case-wide all_passed",
            "arms": ["run", "skip"],
            "prompt_tokens": case.tokens.len(),
            "chunk_rows": case.chunk_rows,
            "path": "fresh",
            "chunk_plan": {
                "chunk_count": run.plan.chunk_count,
                "first_rows": first_rows,
                "row_counts": row_counts,
                "run_head_selection": run.plan.head_selection,
                "skip_head_selection": skip.plan.head_selection,
            },
            "run": {
                "arm": "run", "policy": compare::policy_name(run.policy),
                "hidden_sha256": run_digest, "hidden_bytes": run.hidden.len(),
                "hidden_rows": case.tokens.len(),
            },
            "skip": {
                "arm": "skip", "policy": compare::policy_name(skip.policy),
                "hidden_sha256": skip_digest, "hidden_bytes": skip.hidden.len(),
                "hidden_rows": case.tokens.len(),
            },
            "exact_equal": true,
            "hidden_extent_equal": true,
            "hidden_finite": true,
            "chunk_plan_equal": true,
            "claim": "exported hidden-state equivalence only; not token identity, quality, performance, or canonical-arithmetic evidence",
            "not_evidence": ["token identity", "quality", "performance", "canonical arithmetic"],
            "scope": "fresh independent target owners; no process selector, no tolerance, no policy output substitution",
        }))
    }

    fn chunk_head_arm(
        &self,
        case: &BoundaryCheckRequest,
        sidecars: &std::path::Path,
        policy: ChunkHead,
    ) -> Result<HiddenArm> {
        let draft = match &self.draft {
            crate::kernels::cuda::resident_speculation::Draft::Native(model) => {
                crate::kernels::cuda::resident_speculation::Draft::Native(model)
            }
            crate::kernels::cuda::resident_speculation::Draft::Legacy(model) => {
                crate::kernels::cuda::resident_speculation::Draft::Legacy(model)
            }
        };
        let engine = Engines::for_boundary(self.stream, draft, self.config, Path::Fresh);
        let effective_rows = case.chunk_rows.min(case.tokens.len()).max(5);
        ensure!(
            engine.stream.max_rows() == effective_rows,
            "equivalence chunk extent differs from the resolved stream"
        );
        let prefilled = engine.prefill_explicit(&case.tokens, policy)?;
        let row_bytes = engine.stream.hidden_width() * 2;
        let bytes = case
            .tokens
            .len()
            .checked_mul(row_bytes)
            .context("chunk-head hidden extent overflow")?;
        ensure!(
            prefilled.hidden.len() == bytes,
            "chunk-head hidden export extent mismatch"
        );
        let hidden = compare::Blob::capture(sidecars, bytes, |offset, data| {
            prefilled.hidden.download_at(offset, data)?;
            ensure_finite_hidden(offset, data)
        })?;
        let plan = compare::chunk_plan(case.tokens.len(), effective_rows, policy)?;
        Ok(HiddenArm {
            policy,
            hidden,
            plan,
        })
    }
    pub(super) fn fused_prefill_enabled(&self) -> Result<bool> {
        self.boundary_path
            .map_or_else(crate::kernels::mtp_draft_prefill_fused::enabled, |path| {
                Ok(path.fused())
            })
    }

    pub(super) fn boundary_admission(&self, check: &mut CheckContext<'_>) -> Result<()> {
        let capacity = check.request.required_capacity()? > self.config.capacity;
        let wrong_extent = self.reuse.borrow().as_ref().is_some_and(|storage| {
            storage.hidden.len() != check.request.tokens.len() * self.stream.hidden_width() * 2
        });
        if !capacity && !wrong_extent {
            return Ok(());
        }
        let storage = self.reuse.borrow_mut().take();
        let before = storage
            .as_ref()
            .map(|owner| (owner.target.cursor.past(), owner.draft.cursor.past()));
        let drained = self.stream.drain().and(self.context.synchronize());
        let after = storage
            .as_ref()
            .map(|owner| (owner.target.cursor.past(), owner.draft.cursor.past()));
        check.failure_evidence = Some(
            crate::kernels::cuda::stream_forward::prefill_boundary_check::FailureEvidence {
                target_poisoned: storage
                    .as_ref()
                    .is_some_and(|owner| owner.target.cursor.is_poisoned()),
                draft_poisoned: storage
                    .as_ref()
                    .map(|owner| owner.draft.cursor.is_poisoned()),
                live_readers: self.stream.retire_boundary_readers()?,
                streams_drained: drained.is_ok(),
                stale_hidden_readable: {
                    self.stream.invalidate_boundary();
                    self.stream.export_hidden(0, 1).is_ok() || self.stream.verify_hidden(1).is_ok()
                },
                rejected_before_mutation: before == after,
            },
        );
        drained?;
        drop(storage);
        self.stream.invalidate_boundary();
        anyhow::bail!(if capacity {
            "boundary request exceeds capacity"
        } else {
            "MTP session reuse requires the warmup prompt extent"
        });
    }

    pub(in crate::kernels::cuda) fn boundary_trial(
        &self,
        case: &BoundaryCheckRequest,
        check: &mut CheckContext<'_>,
    ) -> Result<Trial> {
        let mut primed = false;
        // A physically impossible warm prompt must reach checked admission,
        // rather than failing before the rejection/recovery receipt exists.
        if case.path.retained() && case.required_capacity()? <= self.config.capacity {
            let mut warm = case.tokens.clone();
            warm[0] = u32::try_from((usize::try_from(warm[0])? + 1) % self.config.vocabulary)?;
            if case.failure == Failure::WrongExtentReuse {
                warm.push(warm[0]);
            }
            span("priming", || {
                let base = self.prefill(&warm, None)?;
                self.speculate(base, &warm, case.depth, 2, &[], None)
            })?;
            ensure!(
                self.reuse.borrow().is_some(),
                "priming failed to retain real storage"
            );
            primed = true;
        }
        let operation: Result<Continuation> = (|| {
            let base = span("prefill", || self.prefill(&case.tokens, Some(&mut *check)))?;
            let ordinary = span("reference_decode", || {
                self.reference(
                    base.target.fork(self.context)?,
                    base.pending,
                    case.output_tokens,
                    &case.stop_tokens,
                )
            })?;
            let speculative = span("speculative_decode", || {
                self.speculate(
                    base,
                    &case.tokens,
                    case.depth,
                    case.output_tokens,
                    &case.stop_tokens,
                    Some(&mut *check),
                )
            })?;
            let (target, draft) = check
                .final_states
                .take()
                .context("real-loop final state callback missing")?;
            Ok(Continuation {
                ordinary_ids: ordinary.tokens,
                speculative_ids: speculative.tokens,
                accepted: speculative.rounds.iter().map(|r| r.accepted).collect(),
                verify_comparisons: std::mem::take(&mut check.verify_comparisons),
                stopped: speculative.stopped,
                discarded_after_stop: speculative.discarded_after_stop,
                rounds: speculative
                    .rounds
                    .iter()
                    .enumerate()
                    .map(|(index, r)| RoundEvidence {
                        base: r.base_past,
                        proposals: r.proposals.len(),
                        accepted: r.accepted,
                        observed: check
                            .cursor_observations
                            .iter()
                            .filter(|o| o.round == index)
                            .cloned()
                            .collect(),
                    })
                    .collect(),
                target,
                draft,
            })
        })();
        let (continuation, failure) = match operation {
            Ok(continuation) => {
                ensure!(
                    continuation
                        .rounds
                        .iter()
                        .flat_map(|r| &r.observed)
                        .eq(check.cursor_observations.iter()),
                    "orphan or out-of-order cursor observations"
                );
                (Some(continuation), None)
            }
            Err(error) => {
                // No owner may be published by the failing shared call. Do not
                // erase the slot here: that would conceal an erroneous retain.
                let retained_owner = self.reuse.borrow().is_some();
                self.stream.drain()?;
                self.context.synchronize()?;
                let site = compare::expected_failure(case)?
                    .context(format!("unexpected real-loop error: {error:#}"))?;
                let admission =
                    matches!(site, FailureSite::Capacity | FailureSite::WrongExtentReuse);
                ensure!(
                    admission || check.injection_observed(),
                    "different failure masked requested injection: {error:#}"
                );
                let evidence = check
                    .failure_evidence
                    .take()
                    .context("real-loop failure cleanup witness missing")?;
                // Production error path has already drained and removed failed
                // owners. The recovery request must use independent fresh owners.
                let recovery_prompt = &case.tokens[..1];
                let draft = match &self.draft {
                    crate::kernels::cuda::resident_speculation::Draft::Native(model) => {
                        crate::kernels::cuda::resident_speculation::Draft::Native(model)
                    }
                    crate::kernels::cuda::resident_speculation::Draft::Legacy(model) => {
                        crate::kernels::cuda::resident_speculation::Draft::Legacy(model)
                    }
                };
                let mut independent = Engines::for_stream(self.stream, draft, self.config);
                independent.reuse_enabled = false;
                independent.boundary_path =
                    Some(crate::kernels::prefill_boundary_check::Path::Fresh);
                let recovery = independent
                    .prefill(recovery_prompt, None)
                    .and_then(|base| independent.reference(base.target, base.pending, 2, &[]));
                (
                    None,
                    Some(FailureReceipt {
                        site,
                        error: format!("{error:#}"),
                        target_poisoned: evidence.target_poisoned,
                        draft_poisoned: evidence.draft_poisoned,
                        retained_owner,
                        live_readers: evidence.live_readers,
                        streams_drained: evidence.streams_drained,
                        stale_hidden_readable: evidence.stale_hidden_readable,
                        next_request_succeeded: recovery.is_ok(),
                        rejected_before_mutation: evidence.rejected_before_mutation,
                    }),
                )
            }
        };
        Ok(Trial {
            boundaries: std::mem::take(&mut check.boundaries),
            continuation,
            failure,
            retained_primed: primed,
            draft_chunk_rows: check.draft_chunk_rows,
        })
    }
}

/// Every exported hidden value must be a finite BF16 number. The snapshot
/// chunk size keeps each read contiguous and even-aligned.
fn ensure_finite_hidden(offset: usize, bytes: &[u8]) -> Result<()> {
    ensure!(
        offset.is_multiple_of(2) && bytes.len().is_multiple_of(2),
        "misaligned chunk-head hidden export"
    );
    for pair in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*pair);
        ensure!(
            f32::from_bits(u32::from(bits) << 16).is_finite(),
            "non-finite chunk-head hidden value at byte {offset}"
        );
    }
    Ok(())
}

fn hidden_digest(blob: &compare::Blob) -> Result<String> {
    let value = serde_json::to_value(blob)?;
    let sha256 = value["sha256"]
        .as_str()
        .context("chunk-head hidden digest missing")?;
    ensure!(
        sha256.len() == 64
            && sha256
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
        "chunk-head hidden digest is not lowercase sha256"
    );
    Ok(sha256.to_owned())
}
