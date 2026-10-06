//! NInfer-shaped GDN gating projection for prefill
//! (`MESH_SPECIALIZE_GDN_GATING_SCHEDULE`, default `ninfer`; `split` keeps the
//! two `bf16_linear_decode` launches plus the gates kernel).
//!
//! For 9..=2048 rows of the 27B shape (hidden 5120, 48 value heads) one BF16
//! MMA launch computes the `a` and `b` projections as split-K FP32 partials and
//! a second launch reduces them in fixed order and applies the gate epilogue,
//! writing `beta`, `g` and `decay` exactly where the gates kernel would. The
//! gate reads FP32 accumulators, so `a`/`b` are no longer rounded to BF16
//! first. Device code lives in `kernels/nvptx/gdn_gating_ninfer*`.

use super::super::driver::{Function, Module};
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::ArenaPlan,
    program::{Shapes, Slots},
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_GDN_GATING_SCHEDULE";
const HIDDEN: usize = 5120;
const HEADS: usize = 48;
const MIN_ROWS: usize = 9;
const MAX_ROWS: usize = 2048;
const SPLIT8_MAX_ROWS: usize = 1024;
/// Output columns per token: 48 `a` then 48 `b`.
const COLUMNS: usize = 2 * HEADS;
const TILE_ROWS: usize = 128;
const KERNELS: [&str; 3] = [
    "gdn_gating_ninfer_partial_split8",
    "gdn_gating_ninfer_partial_split4",
    "gdn_gating_ninfer_finish",
];
const PARTIALS: &str = "gdn.gating.partials";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Split,
    Ninfer,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Ninfer => "ninfer",
        }
    }

    /// Whether a `rows`-row forward of `s` uses the NInfer gating launches.
    pub(super) fn applies(self, s: &Shapes, rows: usize) -> bool {
        self == Self::Ninfer
            && (MIN_ROWS..=MAX_ROWS).contains(&rows)
            && s.hidden == HIDDEN
            && s.gdn_value_heads == HEADS
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("split") => Ok(Schedule::Split),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be split or ninfer (found {other:?})"),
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

const fn splits(rows: usize) -> usize {
    if rows <= SPLIT8_MAX_ROWS { 8 } else { 4 }
}

pub(super) struct Kernels<'m, 'ctx> {
    split8: Function<'m, 'ctx>,
    split4: Function<'m, 'ctx>,
    finish: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| {
            module
                .function(name)
                .with_context(|| format!("resolve NInfer GDN gating kernel {name}"))
        };
        Ok(Self {
            split8: get(KERNELS[0])?,
            split4: get(KERNELS[1])?,
            finish: get(KERNELS[2])?,
        })
    }
}

/// FP32 `[split][token][96]` partials sized for every forward of up to
/// `rows` rows (a program planned at its maximum also runs shorter forwards).
pub(super) fn buffer(rows: usize) -> (&'static str, usize) {
    let worst = (8 * rows.min(SPLIT8_MAX_ROWS)).max(4 * rows);
    (PARTIALS, worst * COLUMNS * 4)
}

/// Partials address; `None` when the plan has none.
pub(super) fn resolve(plan: &ArenaPlan, base: u64) -> Result<Option<u64>> {
    if plan.offset(PARTIALS).is_none() {
        return Ok(None);
    }
    base.checked_add(u64::try_from(plan.get(PARTIALS)?.offset)?)
        .context("arena address overflow for `gdn.gating.partials`")
        .map(Some)
}

pub(super) fn report(schedule: Schedule) -> Value {
    json!({
        "schedule": schedule.name(),
        "kernels": KERNELS,
        "applies_to": format!("forward rows {MIN_ROWS}..={MAX_ROWS}, hidden {HIDDEN}, {HEADS} value heads, FP32 a_log/dt_bias"),
        "splits": format!("8 up to {SPLIT8_MAX_ROWS} rows, else 4"),
        "arithmetic": "BF16 MMA, FP32 split-K partials reduced in fixed order; gate reads FP32 a/b",
    })
}

/// Enqueue the partial and finish launches; writes `slots.gdn.gates`.
pub(super) fn enqueue(
    e: &Enqueue<'_, '_, '_, '_>,
    slots: &Slots,
    [a, b, a_log, dt_bias]: [u64; 4],
    f32_params: bool,
    rows: usize,
) -> Result<()> {
    ensure!(
        f32_params,
        "NInfer GDN gating needs FP32 a_log/dt_bias; set {ENV}=split"
    );
    let kernels = e
        .kernels
        .gdn_gating_ninfer
        .as_ref()
        .context("NInfer GDN gating kernels were not resolved")?;
    let partials = slots
        .gdn_gating
        .context("NInfer GDN gating workspace was not planned")?;
    let g = &slots.gdn;
    let rows_u32 = to_u32(rows)?;
    let split = splits(rows);
    let (partial, threads) = if split == 8 {
        (&kernels.split8, 256)
    } else {
        (&kernels.split4, 512)
    };
    e.launch(
        partial,
        [to_u32(rows.div_ceil(TILE_ROWS))?, 3, to_u32(split)?],
        [threads, 1, 1],
        Args::new()
            .ptrs(&[g.norm.out, a, b, partials])
            .u32(rows_u32),
    )?;
    e.launch(
        &kernels.finish,
        [to_u32((rows * HEADS).div_ceil(256))?, 1, 1],
        [256, 1, 1],
        Args::new()
            .ptrs(&[partials, a_log, dt_bias])
            .ptrs(&g.gates)
            .u32(rows_u32)
            .u32(to_u32(split)?),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    #[test]
    fn applies_to_prefill_rows_of_the_27b_shape() {
        let s = qwen();
        assert!(!Schedule::Ninfer.applies(&s, 8));
        assert!(Schedule::Ninfer.applies(&s, 9));
        assert!(Schedule::Ninfer.applies(&s, 2048));
        assert!(!Schedule::Ninfer.applies(&s, 2049));
        assert!(!Schedule::Split.applies(&s, 512));
        let other = Shapes {
            gdn_value_heads: 32,
            ..s
        };
        assert!(!Schedule::Ninfer.applies(&other, 512));
    }

    #[test]
    fn partials_follow_split_choice() {
        assert_eq!(buffer(1024).1, 8 * 1024 * 96 * 4);
        assert_eq!(buffer(1025).1, 8 * 1024 * 96 * 4);
        assert_eq!(buffer(2048).1, 8 * 1024 * 96 * 4);
        assert_eq!(buffer(16).1, 8 * 16 * 96 * 4);
    }

    #[test]
    fn defaults_to_ninfer_and_rejects_junk() {
        assert_eq!(parse(None).expect("default"), Schedule::Ninfer);
        assert_eq!(parse(Some("split")).expect("split"), Schedule::Split);
        assert!(parse(Some("Ninfer")).is_err());
    }
}
