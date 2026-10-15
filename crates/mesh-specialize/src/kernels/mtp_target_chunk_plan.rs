//! Pure interval plan for draft prefill aligned to target-prefill chunks.

use anyhow::{Result, bail};

#[path = "mtp_target_chunk_plan/tests.rs"]
#[cfg(test)]
mod tests;

const MAX_PROMPT_ROWS: usize = 40_960;
const MAX_CHUNK_ROWS: usize = 2_048;
const MIN_DRAFT_ROWS: usize = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub global_first: usize,
    pub local_first: usize,
    pub rows: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetChunk {
    pub first_row: usize,
    pub rows: usize,
    /// Consecutive non-final intervals; boundary intersections may be 1..=5 rows.
    pub non_final: Vec<Span>,
    /// Tail rows to retain before this target chunk overwrites its arena.
    pub stage_final_rows: Option<Span>,
    /// True only for the globally last target chunk.
    pub finalize_seed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub target_chunks: Vec<TargetChunk>,
    pub seed_first: usize,
    pub seed_rows: usize,
}

impl Plan {
    /// Constructs a plan covering each hidden prompt row exactly once.
    ///
    /// # Errors
    /// Returns an error when any row count is outside its supported range.
    pub fn new(
        prompt_rows: usize,
        target_chunk_rows: usize,
        draft_chunk_rows: usize,
    ) -> Result<Self> {
        if !(1..=MAX_PROMPT_ROWS).contains(&prompt_rows) {
            bail!("prompt rows must be in 1..={MAX_PROMPT_ROWS}");
        }
        if !(1..=MAX_CHUNK_ROWS).contains(&target_chunk_rows) {
            bail!("target chunk rows must be in 1..={MAX_CHUNK_ROWS}");
        }
        if !(MIN_DRAFT_ROWS..=MAX_CHUNK_ROWS).contains(&draft_chunk_rows) {
            bail!("draft chunk rows must be in {MIN_DRAFT_ROWS}..={MAX_CHUNK_ROWS}");
        }

        let seed_rows = ((prompt_rows - 1) % MIN_DRAFT_ROWS) + 1;
        let seed_first = prompt_rows - seed_rows;
        let target_chunks =
            build_target_chunks(prompt_rows, target_chunk_rows, draft_chunk_rows, seed_first);
        Ok(Self {
            target_chunks,
            seed_first,
            seed_rows,
        })
    }
}

fn build_target_chunks(
    prompt_rows: usize,
    target_chunk_rows: usize,
    draft_chunk_rows: usize,
    seed_first: usize,
) -> Vec<TargetChunk> {
    let mut target_chunks = Vec::new();
    let mut first_row = 0;
    while first_row < prompt_rows {
        let rows = target_chunk_rows.min(prompt_rows - first_row);
        let end_row = first_row + rows;
        let non_final_end = end_row.min(seed_first);
        let mut non_final = Vec::new();
        let mut span_first = first_row;
        while span_first < non_final_end {
            let span_rows = draft_chunk_rows.min(non_final_end - span_first);
            non_final.push(Span {
                global_first: span_first,
                local_first: span_first - first_row,
                rows: span_rows,
            });
            span_first += span_rows;
        }
        let tail_first = first_row.max(seed_first);
        let stage_final_rows = (tail_first < end_row).then(|| Span {
            global_first: tail_first,
            local_first: tail_first - first_row,
            rows: end_row - tail_first,
        });
        target_chunks.push(TargetChunk {
            first_row,
            rows,
            non_final,
            stage_final_rows,
            finalize_seed: end_row == prompt_rows,
        });
        first_row = end_row;
    }
    target_chunks
}
