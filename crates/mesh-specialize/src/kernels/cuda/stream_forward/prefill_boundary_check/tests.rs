use super::*;
use crate::{engine::layout::Layout, packages::qwen3_8_27b::schedule::Schedule};

fn request() -> BoundaryCheckRequest {
    BoundaryCheckRequest {
        tokens: vec![7; 2049],
        chunk_rows: 2048,
        capacity: 40960,
        output_tokens: 16,
        path: Path::Fresh,
        depth: 4,
        graph: Graph::Auto,
        kv: Kv::Bf16,
        stop_tokens: Vec::new(),
        failure: Failure::None,
    }
}

#[test]
fn defined_ranges_cover_every_recurrence_and_only_valid_kv() {
    // Given both canonical layouts, when planning two active rows, then exclude capacity tails.
    for (dtype, kv, stride) in [
        (crate::kernels::kv_dtype::KvDtype::Bf16, Kv::Bf16, 2048),
        (crate::kernels::kv_dtype::KvDtype::Fp8, Kv::Fp8, 1024),
    ] {
        let layout = Schedule::with_kv_dtype(8, dtype).unwrap().states;
        let ranges = compare::defined_ranges(&layout, 2, 8, kv).unwrap();
        assert_eq!(ranges.len(), layout.regions.len());
        assert_eq!(
            ranges.iter().filter(|r| r.name.contains(".gdn.")).count(),
            96
        );
        for range in ranges {
            let expected =
                if range.name.ends_with(".attention.k") || range.name.ends_with(".attention.v") {
                    2 * stride
                } else if range.name.ends_with("_scale") {
                    16
                } else if range.name.ends_with("_status") {
                    32
                } else {
                    usize::try_from(layout.region(&range.name).unwrap().length).unwrap()
                };
            assert_eq!(range.bytes, expected);
        }
    }
}

#[test]
fn zero_draft_frontier_never_reads_stale_storage() {
    // Given an unadvanced retained draft, when captured, then no old KV byte is read.
    let layout = Layout::new([
        ("mtp.attention.k".into(), 8 * 2048),
        ("mtp.attention.v".into(), 8 * 2048),
    ])
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let state = compare::read_defined(
        directory.path(),
        &layout,
        0,
        8,
        false,
        Kv::Bf16,
        |_, _, _| panic!("stale tail read"),
    )
    .unwrap();
    assert!(state.regions.iter().all(|r| r.data.is_empty()));
}

#[test]
fn readback_never_requests_uninitialized_capacity_tail() {
    // Given poisoned capacity tails, when reading the active prefix, then only active bytes reach the reader.
    let layout = Layout::new([("mtp.attention.k".into(), 8 * 1024)]).unwrap();
    let mut read_bytes = 0;
    let directory = tempfile::tempdir().unwrap();
    let state = compare::read_defined(
        directory.path(),
        &layout,
        3,
        8,
        false,
        Kv::Fp8,
        |_, offset, bytes| {
            assert_eq!(offset, 0);
            assert_eq!(bytes.len(), 3 * 1024);
            read_bytes += bytes.len();
            bytes.fill(9);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(read_bytes, 3072);
    let expected = compare::Blob::capture(directory.path(), 3072, |_, bytes| {
        bytes.fill(9);
        Ok(())
    })
    .unwrap();
    state.regions[0]
        .data
        .compare("readback", &expected)
        .unwrap();
}

#[test]
fn comparator_reports_first_mismatch_and_length_errors() {
    // Given differing defined bytes, when compared, then identify the first logical byte.
    let error = compare::bytes("kv", &[1, 2, 3], &[1, 9, 8]).unwrap_err();
    assert!(error.to_string().contains("byte 1"));
    assert!(compare::bytes("kv", &[1], &[]).is_err());
}

#[test]
fn range_admission_rejects_unknown_regions_wrong_dtype_and_frontier() {
    // Given malformed layouts/frontiers, when planned, then fail before readback.
    let unknown = Layout::new([("mystery".into(), 16)]).unwrap();
    assert!(compare::defined_ranges(&unknown, 1, 8, Kv::Bf16).is_err());
    let scale = Layout::new([("mtp.attention.k_scale".into(), 64)]).unwrap();
    assert!(compare::defined_ranges(&scale, 1, 8, Kv::Bf16).is_err());
    assert!(compare::defined_ranges(&scale, 9, 8, Kv::Fp8).is_err());
}

#[test]
fn planner_preserves_onechunk_and_cross_chunk_boundaries() {
    // Given the bounded matrix, when bound to frozen IDs, then keep exact chunk partitions.
    let cases = scenarios::phase_b(Kv::Fp8, Graph::Auto, 2048).unwrap();
    assert_eq!(cases.len(), 18);
    let ids = vec![7; 32767];
    let request = cases
        .iter()
        .find(|c| c.prompt_tokens == 2049)
        .unwrap()
        .bind(&ids)
        .unwrap();
    assert_eq!(request.chunks(), [(0, 2048), (2048, 1)]);
    assert_eq!(cases[0].bind(&ids).unwrap().chunks(), [(0, 2047)]);
    assert!(cases[0].bind(&[]).is_err());
}

#[test]
fn chunk_head_plan_covers_boundary_rows_for_both_policies() {
    // Given every required prompt boundary, when both explicit policies plan
    // the same prompt, then only the final chunk selects under skip.
    for rows in [1, 2_047, 2_048, 2_049, 4_096, 8_192, 32_767] {
        let run = compare::chunk_plan(rows, 2_048, ChunkHead::Run).unwrap();
        let skip = compare::chunk_plan(rows, 2_048, ChunkHead::Skip).unwrap();
        assert_eq!(run.chunk_count, rows.div_ceil(2_048));
        assert_eq!(run.chunk_count, skip.chunk_count);
        assert_eq!(run.chunks, skip.chunks);
        assert!(run.head_selection.iter().all(|&selected| selected));
        assert_eq!(skip.head_selection.last(), Some(&true));
        assert!(
            skip.head_selection[..skip.chunk_count - 1]
                .iter()
                .all(|&selected| !selected)
        );
        compare::chunk_head_plans(&run, &skip).unwrap();
        assert_eq!(compare::policy_name(ChunkHead::Run), "run");
        assert_eq!(compare::policy_name(ChunkHead::Skip), "skip");
    }
    assert!(compare::chunk_plan(0, 2_048, ChunkHead::Run).is_err());
    assert!(compare::chunk_plan(1, 0, ChunkHead::Run).is_err());
}

#[test]
fn chunk_head_plan_rejects_wrong_selection_or_partition() {
    // Given valid plans, when a policy selection or chunk partition changes,
    // then the comparison fails rather than accepting the wrong plan.
    let run = compare::chunk_plan(2_049, 2_048, ChunkHead::Run).unwrap();
    let skip = compare::chunk_plan(2_049, 2_048, ChunkHead::Skip).unwrap();
    let mut wrong_run = run.clone();
    wrong_run.head_selection[0] = false;
    assert!(compare::chunk_head_plans(&wrong_run, &skip).is_err());
    let mut wrong_skip = skip.clone();
    wrong_skip.head_selection[0] = true;
    assert!(compare::chunk_head_plans(&run, &wrong_skip).is_err());
    let other = compare::chunk_plan(2_049, 512, ChunkHead::Run).unwrap();
    assert!(compare::chunk_head_plans(&run, &other).is_err());
}

#[test]
fn capacity_rejection_takes_precedence_over_fault_injection() {
    // Given a prompt exceeding reservation, when adjudicated, then never claim the unreachable fault.
    let mut case = request();
    case.capacity = 2050;
    case.failure = Failure::ForwardAt(1);
    assert_eq!(
        compare::expected_failure(&case).unwrap(),
        Some(FailureSite::Capacity)
    );
}

#[test]
fn qualification_executes_both_explicit_policies_and_rejects_missing_fault() {
    // Given a final-drain case, when the loop returns no fault, then fail rather than count selector equality.
    let mut case = request();
    case.failure = Failure::FinalDrain;
    let mut policies = Vec::new();
    let result = qualify(&case, |policy| {
        policies.push(policy);
        Ok(Trial {
            boundaries: vec![],
            continuation: None,
            failure: None,
            retained_primed: false,
            draft_chunk_rows: 2048,
        })
    });
    assert_eq!(result.unwrap()["all_passed"], false);
    assert_eq!(policies, [ChunkHead::Run, ChunkHead::Skip]);
}

#[test]
fn cleanup_must_finish_and_preserve_error_site() {
    // Given an injected failure, when cleanup leaks a reader, then fail closed.
    let mut case = request();
    case.failure = Failure::FinalDrain;
    let trial = |live_readers| Trial {
        boundaries: vec![],
        continuation: None,
        retained_primed: false,
        draft_chunk_rows: 2048,
        failure: Some(FailureReceipt {
            site: FailureSite::FinalDrain,
            error: "injected".into(),
            target_poisoned: true,
            draft_poisoned: Some(true),
            retained_owner: false,
            live_readers,
            streams_drained: true,
            stale_hidden_readable: false,
            next_request_succeeded: true,
            rejected_before_mutation: false,
        }),
    };
    assert!(compare::trials(&case, &trial(0), &trial(0)).is_ok());
    assert!(compare::trials(&case, &trial(1), &trial(0)).is_err());
}

#[test]
fn fused_frontier_matches_original_append_partitions() {
    // Given actual draft partitions, when target exports become available, then observe append completion, not target cursor.
    assert_eq!(compare::fused_frontier(2049, 512, 2048), 0);
    assert_eq!(compare::fused_frontier(2049, 2048, 2048), 2045);
    assert_eq!(compare::fused_frontier(4097, 2048, 2048), 2048);
    assert_eq!(compare::fused_frontier(4097, 4096, 2048), 4095);
    assert_eq!(compare::fused_frontier(1, 1, 2048), 0);
}

#[test]
fn case_fault_indices_and_required_extents_are_checked() {
    // Given a two-chunk request, when validating fault/capacity boundaries, then preserve exact legal extent.
    let mut case = request();
    assert_eq!(case.required_capacity().unwrap(), 2069);
    case.failure = Failure::ExportAt(2);
    assert!(case.validate().is_err());
    case.failure = Failure::WrongExtentReuse;
    assert!(case.validate().is_err());
    case.path = Path::Retained;
    assert!(case.validate().is_ok());
    case.output_tokens = 0;
    assert!(case.required_capacity().is_err());
}

#[test]
fn qualification_matrix_covers_every_required_boundary_path_and_depth() {
    for kv in [Kv::Bf16, Kv::Fp8] {
        for graph in [Graph::Off, Graph::Auto] {
            let cases = scenarios::qualification(kv, graph);
            assert_eq!(cases.len(), 56);
            let tokens = vec![7; 32767];
            for path in [
                Path::Fresh,
                Path::Retained,
                Path::Fused,
                Path::RetainedFused,
            ] {
                for rows in [1, 2047, 2048, 2049, 4096, 8192, 32767] {
                    for depth in [1, 4] {
                        let found: Vec<_> = cases
                            .iter()
                            .filter(|c| {
                                c.path == path && c.prompt_tokens == rows && c.depth == depth
                            })
                            .collect();
                        assert_eq!(found.len(), 1);
                        let case = found[0];
                        assert_eq!((case.kv, case.graph, case.chunk_rows), (kv, graph, 2048));
                        assert!(case.bind(&tokens).is_ok());
                    }
                }
            }
        }
    }
}

#[test]
fn wrong_middle_observation_fails_even_when_final_cursor_matches() {
    let mut case = request();
    case.output_tokens = 5;
    case.depth = 1;
    let state = |past| compare::State {
        past,
        capacity: case.capacity,
        poisoned: false,
        regions: vec![],
    };
    let mut continuation = Continuation {
        ordinary_ids: vec![7; 5],
        speculative_ids: vec![7; 5],
        verify_comparisons: vec![],
        stopped: false,
        discarded_after_stop: 0,
        accepted: vec![1, 1],
        rounds: (0..2)
            .map(|index| {
                let base = case.tokens.len() + index * 2;
                RoundEvidence {
                    base,
                    proposals: 1,
                    accepted: 1,
                    observed: vec![
                        CursorObservation {
                            round: index,
                            phase: CursorPhase::Verify,
                            target: base + 2,
                            draft: base,
                        },
                        CursorObservation {
                            round: index,
                            phase: CursorPhase::Fold,
                            target: base + 2,
                            draft: base,
                        },
                        CursorObservation {
                            round: index,
                            phase: CursorPhase::Teacher,
                            target: base + 2,
                            draft: base + 2,
                        },
                    ],
                }
            })
            .collect(),
        target: state(case.tokens.len() + 4),
        draft: state(case.tokens.len() + 4),
    };
    compare::validate_rounds(&case, &continuation).unwrap();
    continuation.rounds[0].observed[1].draft += 1;
    assert!(
        compare::validate_rounds(&case, &continuation)
            .unwrap_err()
            .to_string()
            .contains("round 0")
    );
    continuation.rounds[0].observed[1].draft -= 1;
    continuation.rounds[0].observed.swap(0, 1);
    assert!(compare::validate_rounds(&case, &continuation).is_err());
    continuation.rounds[0].observed.swap(0, 1);
    continuation.rounds[1].observed.pop();
    assert!(compare::validate_rounds(&case, &continuation).is_err());
}

#[test]
fn final_plain_round_requires_verify_only_and_untaught_draft() {
    let mut case = request();
    case.output_tokens = 2;
    let base = case.tokens.len();
    let state = |past| compare::State {
        past,
        capacity: case.capacity,
        poisoned: false,
        regions: vec![],
    };
    let mut continuation = Continuation {
        ordinary_ids: vec![7; 2],
        speculative_ids: vec![7; 2],
        verify_comparisons: vec![],
        stopped: false,
        discarded_after_stop: 0,
        accepted: vec![0],
        rounds: vec![RoundEvidence {
            base,
            proposals: 0,
            accepted: 0,
            observed: vec![CursorObservation {
                round: 0,
                phase: CursorPhase::Verify,
                target: base + 1,
                draft: base,
            }],
        }],
        target: state(base + 1),
        draft: state(base),
    };
    compare::validate_rounds(&case, &continuation).unwrap();
    continuation.draft.past += 1;
    assert!(compare::validate_rounds(&case, &continuation).is_err());
    continuation.draft.past -= 1;
    continuation.accepted.push(0);
    assert!(compare::validate_rounds(&case, &continuation).is_err());
}

#[test]
fn stopped_first_output_requires_no_round_and_no_target_advance() {
    let mut case = request();
    case.stop_tokens = vec![248046];
    let state = || compare::State {
        past: case.tokens.len(),
        capacity: case.capacity,
        poisoned: false,
        regions: vec![],
    };
    let mut continuation = Continuation {
        ordinary_ids: vec![248046],
        speculative_ids: vec![248046],
        accepted: vec![],
        rounds: vec![],
        verify_comparisons: vec![],
        stopped: true,
        discarded_after_stop: 0,
        target: state(),
        draft: state(),
    };
    compare::validate_rounds(&case, &continuation).unwrap();
    continuation.stopped = false;
    assert!(compare::validate_rounds(&case, &continuation).is_err());
    continuation.stopped = true;
    continuation.speculative_ids.push(7);
    assert!(compare::validate_rounds(&case, &continuation).is_err());
}

#[test]
fn mid_round_stop_retains_eos_but_accounts_for_consumed_discarded_rows() {
    let mut case = request();
    case.output_tokens = 16;
    case.stop_tokens = vec![9];
    let base = case.tokens.len();
    let state = || compare::State {
        past: base + 4,
        capacity: case.capacity,
        poisoned: false,
        regions: vec![],
    };
    let mut continuation = Continuation {
        ordinary_ids: vec![7, 8, 9],
        speculative_ids: vec![7, 8, 9],
        accepted: vec![3],
        rounds: vec![RoundEvidence {
            base,
            proposals: 4,
            accepted: 3,
            observed: vec![
                CursorObservation {
                    round: 0,
                    phase: CursorPhase::Verify,
                    target: base + 5,
                    draft: base,
                },
                CursorObservation {
                    round: 0,
                    phase: CursorPhase::Fold,
                    target: base + 4,
                    draft: base,
                },
                CursorObservation {
                    round: 0,
                    phase: CursorPhase::Teacher,
                    target: base + 4,
                    draft: base + 4,
                },
            ],
        }],
        verify_comparisons: vec![],
        stopped: true,
        discarded_after_stop: 2,
        target: state(),
        draft: state(),
    };
    compare::validate_rounds(&case, &continuation).unwrap();
    continuation.discarded_after_stop = 1;
    assert!(compare::validate_rounds(&case, &continuation).is_err());
    continuation.discarded_after_stop = 2;
    continuation.speculative_ids.push(7);
    assert!(compare::validate_rounds(&case, &continuation).is_err());
}

#[test]
fn failure_draft_witness_is_phase_appropriate_and_admission_is_unchanged() {
    let mut case = request();
    let mut trial = Trial {
        boundaries: vec![],
        continuation: None,
        retained_primed: false,
        draft_chunk_rows: 2048,
        failure: Some(FailureReceipt {
            site: FailureSite::FinalDrain,
            error: "injected".into(),
            target_poisoned: true,
            draft_poisoned: Some(true),
            retained_owner: false,
            live_readers: 0,
            streams_drained: true,
            stale_hidden_readable: false,
            next_request_succeeded: true,
            rejected_before_mutation: false,
        }),
    };
    case.failure = Failure::FinalDrain;
    for poison in [None, Some(false)] {
        trial.failure.as_mut().unwrap().draft_poisoned = poison;
        assert!(compare::trials(&case, &trial, &trial).is_err());
    }
    trial.failure.as_mut().unwrap().draft_poisoned = Some(true);
    compare::trials(&case, &trial, &trial).unwrap();
    for failure in [Failure::ForwardAt(0), Failure::ExportAt(0)] {
        case.failure = failure;
        let receipt = trial.failure.as_mut().unwrap();
        receipt.site = compare::expected_failure(&case).unwrap().unwrap();
        receipt.draft_poisoned = None;
        compare::trials(&case, &trial, &trial).unwrap();
        case.path = Path::Retained;
        assert!(compare::trials(&case, &trial, &trial).is_err());
        case.path = Path::Fresh;
    }
    case.capacity = 1;
    let receipt = trial.failure.as_mut().unwrap();
    receipt.site = FailureSite::Capacity;
    receipt.target_poisoned = false;
    receipt.rejected_before_mutation = true;
    compare::trials(&case, &trial, &trial).unwrap();
    trial.failure.as_mut().unwrap().rejected_before_mutation = false;
    assert!(compare::trials(&case, &trial, &trial).is_err());
}

#[test]
fn sidecars_compare_exact_bytes_across_chunks_and_reject_tampering() {
    let directory = tempfile::tempdir().unwrap();
    let length = compare::SNAPSHOT_CHUNK_BYTES + 17;
    let make = |different| {
        compare::Blob::capture(directory.path(), length, |offset, bytes| {
            bytes.fill(3);
            if different && offset > 0 {
                bytes[4] = 8;
            }
            Ok(())
        })
        .unwrap()
    };
    let a = make(false);
    let b = make(true);
    let error = a.compare("hidden", &b).unwrap_err().to_string();
    assert!(error.contains(&format!("byte {}", compare::SNAPSHOT_CHUNK_BYTES + 4)));
    a.compare("same", &make(false)).unwrap();
    let value = serde_json::to_value(&a).unwrap();
    assert_eq!(value["bytes"], length);
    assert!(value["sha256"].as_str().unwrap().len() == 64);
    assert!(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(value["path"].as_str().unwrap())
            .is_err()
    );
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(value["path"].as_str().unwrap());
    // Root can bypass readonly permissions; extent validation still rejects it.
    if let Ok(file) = &mut file {
        use std::io::Write;
        file.write_all(&[0]).unwrap();
        assert!(a.compare("tamper", &b).is_err());
    }
}

#[test]
fn repeated_snapshots_share_storage_only_after_exact_byte_comparison() {
    let directory = tempfile::tempdir().unwrap();
    let make = |byte| {
        compare::Blob::capture(directory.path(), 4096, |_, bytes| {
            bytes.fill(byte);
            Ok(())
        })
        .unwrap()
    };
    let first = make(7);
    let repeated = make(7);
    assert_eq!(
        serde_json::to_value(&first).unwrap(),
        serde_json::to_value(&repeated).unwrap()
    );
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 2);
    let different = make(8);
    assert!(first.compare("different", &different).is_err());
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 4);
}

#[test]
fn growing_active_prefixes_reuse_chunks_and_keep_every_file_below_one_megabyte() {
    let directory = tempfile::tempdir().unwrap();
    let mut snapshots = Vec::new();
    for chunks in 1..=4 {
        snapshots.push(
            compare::Blob::capture(
                directory.path(),
                chunks * compare::SNAPSHOT_CHUNK_BYTES,
                |offset, bytes| {
                    bytes.fill(u8::try_from(offset / compare::SNAPSHOT_CHUNK_BYTES).unwrap());
                    Ok(())
                },
            )
            .unwrap(),
        );
    }
    let files: Vec<_> = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    // Four unique data chunks and one manifest for each active prefix.
    assert_eq!(files.len(), 8);
    assert!(
        files
            .iter()
            .all(|e| e.metadata().unwrap().len() < 1024 * 1024)
    );
    for snapshot in snapshots {
        snapshot.compare("stored full bytes", &snapshot).unwrap();
    }
}

#[test]
fn existing_snapshot_rejects_same_extent_readonly_corruption_before_reuse() {
    let directory = tempfile::tempdir().unwrap();
    let make = || {
        compare::Blob::capture(directory.path(), 4096, |_, bytes| {
            bytes.fill(7);
            Ok(())
        })
    };
    make().unwrap();
    let path = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.file_name().unwrap().to_str().unwrap().ends_with("-chunk"))
        .unwrap();
    // Replace the fixture file rather than weakening readonly permissions.
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, vec![8; 4096]).unwrap();
    let mut permissions = std::fs::metadata(&path).unwrap().permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&path, permissions).unwrap();
    assert!(make().is_err());
}

#[test]
fn long32767_snapshots_are_streamed_with_compact_receipts() {
    let directory = tempfile::tempdir().unwrap();
    let mut case = request();
    case.tokens = vec![7; 32767];
    case.output_tokens = 256;
    let layout = Layout::new([("mtp.attention.k".into(), (case.capacity * 2048) as u64)]).unwrap();
    let mut snapshots = Vec::new();
    let mut max_read = 0;
    let mut total = 0;
    for end in case
        .chunks()
        .into_iter()
        .map(|(first, rows)| first + rows)
        .chain([32767])
    {
        let state = compare::read_defined(
            directory.path(),
            &layout,
            end,
            case.capacity,
            false,
            Kv::Bf16,
            |_, offset, bytes| {
                max_read = max_read.max(bytes.len());
                assert!(offset + bytes.len() <= end * 2048);
                bytes.fill(0xA5);
                Ok(())
            },
        )
        .unwrap();
        total += state.regions[0].data.len();
        state.regions[0]
            .data
            .compare("long exact self read", &state.regions[0].data)
            .unwrap();
        snapshots.push(state);
    }
    assert_eq!(total, 311294 * 2048);
    assert!(max_read <= compare::SNAPSHOT_CHUNK_BYTES);
    assert!(serde_json::to_vec(&snapshots).unwrap().len() < 16384);
}

#[test]
fn shared_chunk_compare_still_rejects_tampered_file_and_receipt_digest() {
    let directory = tempfile::tempdir().unwrap();
    let length = 2 * compare::SNAPSHOT_CHUNK_BYTES + 5;
    let make = |byte| {
        compare::Blob::capture(directory.path(), length, move |_, bytes| {
            bytes.fill(byte);
            Ok(())
        })
        .unwrap()
    };
    let (a, same, other) = (make(4), make(4), make(5));
    a.compare("shared", &same).unwrap();
    let mut forged = serde_json::to_value(&same).unwrap();
    forged["sha256"] = serde_json::Value::String(
        serde_json::to_value(&other).unwrap()["sha256"]
            .as_str()
            .unwrap()
            .to_owned(),
    );
    let forged: compare::Blob = serde_json::from_value(forged).unwrap();
    assert!(a.compare("forged right digest", &forged).is_err());
    assert!(forged.compare("forged left digest", &a).is_err());
    let error = a.compare("differs", &other).unwrap_err().to_string();
    assert!(error.contains("first mismatch byte 0: 4 != 5"));
    let path = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name().unwrap().to_str().unwrap().ends_with("-chunk")
                && std::fs::read(p).unwrap()[0] == 4
                && std::fs::metadata(p).unwrap().len() == 5
        })
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, vec![9; 5]).unwrap();
    let mut permissions = std::fs::metadata(&path).unwrap().permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&path, permissions).unwrap();
    assert!(a.compare("tampered shared chunk", &same).is_err());
    assert!(a.compare("tampered self", &a).is_err());
}

#[test]
#[ignore = "CPU benchmark; run with --release -- --ignored --nocapture"]
fn snapshot_cpu_benchmark() {
    const BYTES: usize = 256 * 1024 * 1024;
    let fill = |salt: u64| {
        move |offset: usize, bytes: &mut [u8]| {
            for (index, word) in bytes.chunks_mut(8).enumerate() {
                let value = u64::try_from(offset / 8 + index).unwrap() ^ salt;
                word.copy_from_slice(&value.to_le_bytes()[..word.len()]);
            }
            Ok(())
        }
    };
    let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let time = |name: &str, run: &mut dyn FnMut()| {
        let start = std::time::Instant::now();
        run();
        println!("snapshot-bench {name}: {} ms", start.elapsed().as_millis());
    };
    let capture = |directory: &std::path::Path, salt| {
        compare::Blob::capture(directory, BYTES, fill(salt)).unwrap()
    };
    let mut blobs = Vec::new();
    time("capture_fresh", &mut || {
        blobs.push(capture(first.path(), 0))
    });
    time("capture_dedupe", &mut || {
        blobs.push(capture(first.path(), 0))
    });
    time("capture_other_dir", &mut || {
        blobs.push(capture(second.path(), 0))
    });
    time("capture_different", &mut || {
        blobs.push(capture(first.path(), 1))
    });
    let (a, a_again, a_other, b) = (&blobs[0], &blobs[1], &blobs[2], &blobs[3]);
    time("compare_shared_files", &mut || {
        a.compare("s", a_again).unwrap()
    });
    time("compare_equal_distinct_files", &mut || {
        a.compare("e", a_other).unwrap()
    });
    time("compare_unequal", &mut || {
        assert!(a.compare("u", b).is_err())
    });
    time("all_zero", &mut || assert!(!a.all_zero().unwrap()));
}
