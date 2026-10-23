//! Device qualification of the session-arena zero paths: fill with 0xAB, zero, download, and
//! require every byte to be 0. Elapsed host/device zero times are informational only.
use super::driver::{Buffer, Context};
use super::resident_state::{initialize_arena, zero_ranges};
use crate::kernels::session_zero::Mode;
use crate::{
    engine::layout::Layout, kernels::kv_dtype::KvDtype, packages::qwen3_8_27b::schedule::Schedule,
};
use anyhow::Result;
use serde_json::{Value, json};
use std::time::Instant;

const FILL: u8 = 0xab;
const CHUNK: usize = 1024 * 1024;
const ARENAS: [(&str, usize); 2] = [("target", 643_850_496), ("draft", 160_962_816)];

pub(in crate::kernels) fn run(device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    let mut arenas = Vec::new();
    let mut all_passed = true;
    for (name, bytes) in ARENAS {
        let arena = Buffer::new(&context, bytes)?;
        let host = trial(&arena, Mode::Host)?;
        let device_path = trial(&arena, Mode::Device)?;
        all_passed &= host.0 == 0 && device_path.0 == 0;
        arenas.push(json!({
            "arena": name,
            "bytes": bytes,
            "host_nonzero_bytes": host.0,
            "device_nonzero_bytes": device_path.0,
            "host_zero_ms": host.1,
            "device_zero_ms": device_path.1,
        }));
    }
    let selective = selective_trials(&context)?;
    all_passed &= selective.iter().all(|trial| trial["passed"] == true);
    Ok(json!({
        "all_passed": all_passed,
        "arenas": arenas,
        "selective": selective,
        "timing_note": "informational synthetic arena-zero timing; not model prefill or decode",
    }))
}

fn selective_trials(context: &Context) -> Result<Vec<Value>> {
    let draft = Layout::new([
        ("mtp.attention.k".into(), 128 * 4 * 256 * 2),
        ("mtp.attention.v".into(), 128 * 4 * 256 * 2),
    ])?;
    let layouts = [
        (
            "target_bf16",
            Schedule::with_kv_dtype(128, KvDtype::Bf16)?.states,
        ),
        (
            "target_fp8",
            Schedule::with_kv_dtype(128, KvDtype::Fp8)?.states,
        ),
        ("draft", draft),
    ];
    let mut trials = Vec::new();
    for (name, layout) in layouts {
        let arena = Buffer::new(context, usize::try_from(layout.bytes)?)?;
        let pattern = vec![FILL; CHUNK];
        for offset in (0..arena.len()).step_by(CHUNK) {
            arena.upload_at(offset, &pattern[..(arena.len() - offset).min(CHUNK)])?;
        }
        initialize_arena(&arena, &layout, Mode::Selective)?;
        // Independent oracle: the fixed Qwen schedule contains only these two
        // read-before-write state kinds. Everything else, including padding,
        // must retain poison so a whole-arena clear cannot pass this check.
        let mut mismatch = 0;
        let mut actual = vec![0; CHUNK];
        for offset in (0..arena.len()).step_by(CHUNK) {
            let length = (arena.len() - offset).min(CHUNK);
            let mut expected = vec![FILL; length];
            for region in &layout.regions {
                if region.name.ends_with(".gdn.history") || region.name.ends_with(".gdn.recurrent")
                {
                    let first = usize::try_from(region.offset)?.max(offset);
                    let end = usize::try_from(region.offset + region.length)?.min(offset + length);
                    if first < end {
                        expected[first - offset..end - offset].fill(0);
                    }
                }
            }
            arena.download_at(offset, &mut actual[..length])?;
            mismatch += actual[..length]
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a != b)
                .count();
        }
        trials.push(
            json!({"layout": name, "bytes_checked": arena.len(), "mismatched_bytes": mismatch,
            "passed": mismatch == 0}),
        );
    }
    Ok(trials)
}

fn trial(arena: &Buffer<'_>, mode: Mode) -> Result<(u64, f64)> {
    let pattern = vec![FILL; CHUNK];
    for offset in (0..arena.len()).step_by(CHUNK) {
        let length = (arena.len() - offset).min(CHUNK);
        arena.upload_at(offset, &pattern[..length])?;
    }
    let start = Instant::now();
    zero_ranges(arena, [(0, arena.len())], mode)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut chunk = vec![FILL; CHUNK];
    let mut nonzero = 0_u64;
    for offset in (0..arena.len()).step_by(CHUNK) {
        let length = (arena.len() - offset).min(CHUNK);
        arena.download_at(offset, &mut chunk[..length])?;
        nonzero += chunk[..length].iter().filter(|&&byte| byte != 0).count() as u64;
    }
    Ok((nonzero, elapsed_ms))
}
