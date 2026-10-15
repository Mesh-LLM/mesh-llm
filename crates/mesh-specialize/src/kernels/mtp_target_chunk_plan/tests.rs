use super::{Plan, Span};

const PROMPTS: [usize; 19] = [
    1, 2, 4, 5, 6, 9, 10, 11, 127, 128, 129, 2_047, 2_048, 2_049, 4_095, 4_096, 8_192, 32_767,
    40_960,
];
const TARGET_WIDTHS: [usize; 5] = [1, 5, 64, 127, 2_048];
const DRAFT_WIDTHS: [usize; 4] = [5, 6, 128, 2_048];

#[test]
fn plans_tile_hidden_rows_with_valid_local_ranges_and_one_finalization() {
    for prompt_rows in PROMPTS {
        for target_width in TARGET_WIDTHS {
            for draft_width in DRAFT_WIDTHS {
                let plan = Plan::new(prompt_rows, target_width, draft_width).unwrap();
                let expected_seed_rows = ((prompt_rows - 1) % 5) + 1;
                assert_eq!(plan.seed_rows, expected_seed_rows);
                assert_eq!(plan.seed_first, prompt_rows - expected_seed_rows);
                let mut next_global = 0;
                let mut staged_tail_rows = 0;
                let mut finalizations = 0;
                for chunk in &plan.target_chunks {
                    assert_eq!(chunk.first_row, next_global);
                    assert!((1..=target_width).contains(&chunk.rows));
                    let chunk_end = chunk.first_row + chunk.rows;
                    let is_last = chunk_end == prompt_rows;
                    assert_eq!(chunk.finalize_seed, is_last);
                    finalizations += usize::from(chunk.finalize_seed);
                    for span in &chunk.non_final {
                        assert_eq!(span.global_first, next_global);
                        check_local_range(chunk.first_row, chunk.rows, span);
                        assert!(span.global_first + span.rows <= plan.seed_first);
                        assert!(span.rows <= draft_width);
                        next_global += span.rows;
                    }
                    if let Some(tail) = &chunk.stage_final_rows {
                        assert_eq!(tail.global_first, next_global);
                        check_local_range(chunk.first_row, chunk.rows, tail);
                        assert!(tail.global_first >= plan.seed_first);
                        next_global += tail.rows;
                        staged_tail_rows += tail.rows;
                    }
                }
                assert_eq!(next_global, prompt_rows);
                assert_eq!(staged_tail_rows, expected_seed_rows);
                assert_eq!(finalizations, 1);
            }
        }
    }
}

fn check_local_range(chunk_first: usize, chunk_rows: usize, span: &Span) {
    assert_eq!(span.local_first, span.global_first - chunk_first);
    assert!(span.local_first + span.rows <= chunk_rows);
    assert!(span.rows > 0);
}

#[test]
fn seed_tail_is_exactly_the_global_final_one_to_five_rows() {
    for prompt_rows in PROMPTS {
        let plan = Plan::new(prompt_rows, 2_048, 128).unwrap();
        let tails: Vec<_> = plan
            .target_chunks
            .iter()
            .filter_map(|chunk| chunk.stage_final_rows.as_ref())
            .collect();
        assert_eq!(
            tails.first().map(|tail| tail.global_first),
            Some(plan.seed_first)
        );
        assert_eq!(
            tails.iter().map(|tail| tail.rows).sum::<usize>(),
            plan.seed_rows
        );
        assert!(tails.iter().all(|tail| tail.rows <= 5));
    }
}

#[test]
fn target_boundary_regression_stages_one_global_tail_and_finalizes_once() {
    let plan = Plan::new(2_049, 2_048, 128).unwrap();
    assert_eq!(plan.seed_first, 2_045);
    assert_eq!(plan.seed_rows, 4);
    assert_eq!(plan.target_chunks.len(), 2);
    assert_eq!(
        plan.target_chunks[0].stage_final_rows,
        Some(Span {
            global_first: 2_045,
            local_first: 2_045,
            rows: 3,
        })
    );
    assert!(!plan.target_chunks[0].finalize_seed);
    assert_eq!(
        plan.target_chunks[1].stage_final_rows,
        Some(Span {
            global_first: 2_048,
            local_first: 0,
            rows: 1,
        })
    );
    assert!(plan.target_chunks[1].finalize_seed);
}

#[test]
fn rejects_invalid_ranges_without_overflow() {
    for input in [
        (0, 1, 5),
        (40_961, 1, 5),
        (1, 0, 5),
        (1, 2_049, 5),
        (1, 1, 0),
        (1, 1, 4),
        (1, 1, 2_049),
        (usize::MAX, 1, 5),
        (1, usize::MAX, 5),
        (1, 1, usize::MAX),
    ] {
        assert!(Plan::new(input.0, input.1, input.2).is_err(), "{input:?}");
    }
}

#[test]
fn chunk_before_seed_tail_has_no_staged_rows_and_only_last_chunk_finalizes() {
    let plan = Plan::new(11, 1, 5).unwrap();

    assert_eq!(plan.target_chunks[0].stage_final_rows, None);
    assert!(!plan.target_chunks[0].finalize_seed);
    assert!(plan.target_chunks.last().unwrap().finalize_seed);
    assert_eq!(
        plan.target_chunks
            .iter()
            .filter(|chunk| chunk.finalize_seed)
            .count(),
        1
    );
}
