//! Process-fixed selector for the stream output-head projection.
//!
//! `batched` is the default, matching NInfer's decode and target-verify heads.
//! `mma` keeps the per-row verify head, and `gemv` runs the head through the
//! ordinary FP8 projection path (the `fp8_a16_decode` GEMV under the A16 decode
//! schedule). `mma` launches `fp8_a16_head_mma`, a port of NInfer's FP8 A16
//! sliced-K Tensor Core schedule for [248320, 5120] at T=1 (e31bc99,
//! `shapes/n248320_k5120.cu`, `launch_tile<8>`). It sums the dot product in a
//! different order (BF16 MMA fragments, a 16-way in-CTA split-K reduction), so
//! its logits are not bit-identical to the GEMV. `batched` uses the same kernel
//! for one row and `fp8_a16_head_mma_rows` for 2..=8 rows: one launch projects
//! every verify row, as NInfer's `target_verify_batch` does (d44ab584,
//! `execution/text.cpp`). Each row keeps the single-row arithmetic, because the
//! MMA B columns are independent tokens of the same 8-token tile.
//! Projections outside the fixed shape, alignment or row admission keep the
//! ordinary path.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_HEAD_SCHEDULE";
pub(super) const MMA_KERNEL: &str = "fp8_a16_head_mma";
pub(super) const ROWS_KERNEL: &str = "fp8_a16_head_mma_rows";
/// Output rows and K compiled into the kernel.
pub(super) const CHANNELS: usize = 248_320;
pub(super) const WIDTH: usize = 5120;
/// `Fp8A16SlicedKMmaSchedule<16, 8, 1>`: 16 rows per CTA, 16 K warps.
pub(super) const ROWS_PER_BLOCK: usize = 16;
pub(super) const THREADS: u32 = 512;
/// Tokens in one MMA B tile; the most rows `fp8_a16_head_mma_rows` projects.
pub(super) const MAX_ROWS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Gemv,
    Mma,
    Batched,
}

/// Device addresses the kernel's vector copies and element stores depend on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pointers {
    pub(super) input: u64,
    pub(super) weight: u64,
    pub(super) scale: u64,
    pub(super) values: u64,
    pub(super) raw: u64,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Gemv => "gemv",
            Self::Mma => "mma",
            Self::Batched => "batched",
        }
    }

    /// Whether this process resolves the MMA kernels at all.
    pub(super) fn is_mma(self) -> bool {
        match self {
            Self::Gemv => false,
            Self::Mma | Self::Batched => true,
        }
    }

    /// Whether the verify head projects all rows in one launch.
    pub(super) fn is_batched(self) -> bool {
        match self {
            Self::Gemv | Self::Mma => false,
            Self::Batched => true,
        }
    }

    /// Whether an MMA kernel admits this head projection. `cp.async` copies
    /// need 16-byte aligned input and weight bases; outputs and scales need
    /// element alignment.
    pub(super) fn admits(self, [rows, width, channels]: [usize; 3], p: Pointers) -> bool {
        let rows_admitted = match self {
            Self::Gemv => false,
            Self::Mma => rows == 1,
            Self::Batched => (1..=MAX_ROWS).contains(&rows),
        };
        rows_admitted
            && width == WIDTH
            && channels == CHANNELS
            && p.input.is_multiple_of(16)
            && p.weight.is_multiple_of(16)
            && p.scale.is_multiple_of(2)
            && p.values.is_multiple_of(2)
            && p.raw.is_multiple_of(4)
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("gemv") => Ok(Schedule::Gemv),
        Some("mma") => Ok(Schedule::Mma),
        None | Some("batched") => Ok(Schedule::Batched),
        Some(other) => bail!("{ENV} must be gemv, mma or batched (found {other:?})"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Selects whether a non-final prefill chunk runs the output head.
/// `skip` (default) enqueues only embedding and layers, because the chunk's
/// last-row token is discarded and the head writes nothing a later forward
/// reads. `run` restores the full head and greedy launches for A/B checks.
pub(super) const CHUNK_HEAD_ENV: &str = "MESH_SPECIALIZE_PREFILL_CHUNK_HEAD";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkHead {
    Skip,
    Run,
}

impl ChunkHead {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Skip => "skip",
            Self::Run => "run",
        }
    }
}

fn parse_chunk_head(value: Option<&str>) -> Result<ChunkHead> {
    match value {
        None | Some("skip") => Ok(ChunkHead::Skip),
        Some("run") => Ok(ChunkHead::Run),
        Some(other) => bail!("{CHUNK_HEAD_ENV} must be skip or run (found {other:?})"),
    }
}

pub(super) fn chunk_head() -> Result<ChunkHead> {
    static VALUE: OnceLock<Result<ChunkHead, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(CHUNK_HEAD_ENV) {
        Ok(value) => parse_chunk_head(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_chunk_head(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Target MTP defaults to skipping discarded heads; explicit run restores every head.
pub(super) const MTP_CHUNK_HEAD_ENV: &str = "MESH_SPECIALIZE_MTP_PREFILL_CHUNK_HEAD";

/// Check-only opt-in: prove exported hidden rows are identical between the two
/// chunk-head policies. Production selection never reads this value.
pub(super) const CHUNK_HEAD_EQUIVALENCE_ENV: &str = "MESH_SPECIALIZE_CHUNK_HEAD_EQUIVALENCE";

fn parse_chunk_head_equivalence(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{CHUNK_HEAD_EQUIVALENCE_ENV} must be off or on (found {other:?})"),
    }
}

/// Reads the opt-in check toggle directly; it is intentionally not cached so a
/// case runner can decide per case without touching a process selector.
pub(super) fn chunk_head_equivalence() -> Result<bool> {
    match std::env::var(CHUNK_HEAD_EQUIVALENCE_ENV) {
        Ok(value) => parse_chunk_head_equivalence(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_chunk_head_equivalence(None),
        Err(error) => Err(anyhow!(error)),
    }
}

fn parse_mtp_chunk_head(value: Option<&str>) -> Result<ChunkHead> {
    match value {
        None | Some("skip") => Ok(ChunkHead::Skip),
        Some("run") => Ok(ChunkHead::Run),
        Some(other) => bail!("{MTP_CHUNK_HEAD_ENV} must be run or skip (found {other:?})"),
    }
}

pub(super) fn mtp_chunk_head() -> Result<ChunkHead> {
    static VALUE: OnceLock<Result<ChunkHead, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(MTP_CHUNK_HEAD_ENV) {
        Ok(value) => parse_mtp_chunk_head(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_mtp_chunk_head(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

impl ChunkHead {
    /// Every chunk still runs its body and exports hidden rows; only the final
    /// chunk must select a token when the MTP optimization is enabled.
    pub(super) fn mtp_selects_head(self, final_chunk: bool) -> bool {
        match self {
            Self::Run => true,
            Self::Skip => final_chunk,
        }
    }
}

impl From<ChunkHead> for crate::kernels::prefill_boundary_check::ChunkHead {
    fn from(value: ChunkHead) -> Self {
        match value {
            ChunkHead::Run => Self::Run,
            ChunkHead::Skip => Self::Skip,
        }
    }
}

/// The schedule plus the single-row and multi-row kernel handles it needs:
/// `mma` resolves the single-row kernel, `batched` resolves both.
pub(super) fn resolve<T>(
    get: impl Fn(&str) -> Result<T>,
) -> Result<(Schedule, Option<T>, Option<T>)> {
    let schedule = current()?;
    let single = schedule.is_mma().then(|| get(MMA_KERNEL)).transpose()?;
    let rows = schedule
        .is_batched()
        .then(|| get(ROWS_KERNEL))
        .transpose()?;
    Ok((schedule, single, rows))
}

#[cfg(test)]
mod tests {
    use super::parse_mtp_chunk_head;
    use super::{
        CHANNELS, ChunkHead, MAX_ROWS, Pointers, Schedule, WIDTH, parse, parse_chunk_head,
        parse_chunk_head_equivalence,
    };

    #[test]
    fn mtp_chunk_head_defaults_to_skip_and_preserves_explicit_run() {
        // Given independent ordinary and MTP selectors, when parsed without overrides.
        let ordinary = parse_chunk_head(None).unwrap();
        let mtp = parse_mtp_chunk_head(None).unwrap();

        // Then both defaults skip, and each selector retains its explicit run opt-out.
        assert_eq!(ordinary, ChunkHead::Skip);
        assert_eq!(mtp, ChunkHead::Skip);
        assert_eq!(parse_mtp_chunk_head(Some("run")).unwrap(), ChunkHead::Run);
        assert_eq!(parse_mtp_chunk_head(Some("skip")).unwrap(), mtp);
        for invalid in ["", "off", "on", "0", "1", "Skip", "run ", " skip"] {
            assert!(parse_mtp_chunk_head(Some(invalid)).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn mtp_chunk_head_plan_selects_only_final_chunk_when_enabled() {
        // Given full chunks, single chunks and partial tails.
        for rows in [1_usize, 2_047, 2_048, 2_049, 4_096, 8_192, 32_767] {
            for mode in [ChunkHead::Skip, ChunkHead::Run] {
                // When planning the head for every target chunk.
                let plan: Vec<_> = (0..rows)
                    .step_by(2_048)
                    .map(|first| {
                        let end = (first + 2_048).min(rows);
                        (first, end, mode.mtp_selects_head(end == rows))
                    })
                    .collect();

                // Then all hidden rows remain in the plan, and final selection
                // cannot disappear even for a one-row tail or a one-chunk prompt.
                let mut exported = 0;
                let mut selected = Vec::new();
                for (first, end, head) in plan {
                    assert_eq!(first, exported);
                    exported = end;
                    if head {
                        selected.push(end);
                    }
                }
                assert_eq!(exported, rows);
                assert_eq!(selected.last(), Some(&rows));
                let expected = match mode {
                    ChunkHead::Skip => 1,
                    ChunkHead::Run => rows.div_ceil(2_048),
                };
                assert_eq!(selected.len(), expected, "rows={rows}, mode={mode:?}");
            }
        }
    }

    #[test]
    fn chunk_head_equivalence_defaults_off_and_rejects_unknown_values() {
        // Given no override, when parsed, then the check-only gate stays closed.
        assert!(!parse_chunk_head_equivalence(None).unwrap());
        assert!(!parse_chunk_head_equivalence(Some("off")).unwrap());
        assert!(parse_chunk_head_equivalence(Some("on")).unwrap());

        // Then every empty, boolean-like, cased or padded value is rejected.
        for invalid in ["", "true", "false", "1", "0", "On", "OFF", " on", "on "] {
            assert!(
                parse_chunk_head_equivalence(Some(invalid)).is_err(),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn chunk_head_defaults_to_skip_and_parses_run() {
        assert_eq!(parse_chunk_head(None).unwrap(), ChunkHead::Skip);
        for value in [ChunkHead::Skip, ChunkHead::Run] {
            assert_eq!(parse_chunk_head(Some(value.name())).unwrap(), value);
        }
        for junk in ["", "Skip", "off", "on", "1", "run "] {
            assert!(parse_chunk_head(Some(junk)).is_err(), "{junk:?}");
        }
    }

    const ALIGNED: Pointers = Pointers {
        input: 0x1000,
        weight: 0x2000,
        scale: 0x3002,
        values: 0x4002,
        raw: 0x5004,
    };

    #[test]
    fn defaults_to_batched_and_parses_every_schedule() {
        assert_eq!(parse(None).unwrap(), Schedule::Batched);
        assert_eq!(parse(Some("gemv")).unwrap(), Schedule::Gemv);
        assert_eq!(parse(Some("mma")).unwrap(), Schedule::Mma);
        for schedule in [Schedule::Gemv, Schedule::Mma, Schedule::Batched] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in ["", "MMA", "mma ", "a16", "sliced-k", "1", "GEMV", "Batched"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn gemv_never_admits_the_mma_kernel() {
        assert!(!Schedule::Gemv.admits([1, WIDTH, CHANNELS], ALIGNED));
        assert!(Schedule::Mma.admits([1, WIDTH, CHANNELS], ALIGNED));
        assert!(Schedule::Batched.admits([1, WIDTH, CHANNELS], ALIGNED));
    }

    #[test]
    fn only_batched_admits_several_rows() {
        assert!(!Schedule::Mma.admits([2, WIDTH, CHANNELS], ALIGNED));
        for rows in 2..=MAX_ROWS {
            assert!(Schedule::Batched.admits([rows, WIDTH, CHANNELS], ALIGNED));
        }
        assert!(!Schedule::Batched.admits([0, WIDTH, CHANNELS], ALIGNED));
        assert!(!Schedule::Batched.admits([MAX_ROWS + 1, WIDTH, CHANNELS], ALIGNED));
        assert!(Schedule::Batched.is_batched());
        assert!(!Schedule::Mma.is_batched());
    }

    #[test]
    fn mma_rejects_other_shapes_and_misaligned_copies() {
        for mma in [Schedule::Mma, Schedule::Batched] {
            assert!(!mma.admits([1, 4096, CHANNELS], ALIGNED));
            assert!(!mma.admits([1, WIDTH, CHANNELS - 16], ALIGNED));
            let input = Pointers {
                input: 0x1008,
                ..ALIGNED
            };
            let weight = Pointers {
                weight: 0x2008,
                ..ALIGNED
            };
            let raw = Pointers {
                raw: 0x5002,
                ..ALIGNED
            };
            for pointers in [input, weight, raw] {
                assert!(!mma.admits([1, WIDTH, CHANNELS], pointers));
            }
        }
    }
}
