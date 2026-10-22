//! Device qualification of the session-arena zero paths: fill with 0xAB, zero, download, and
//! require every byte to be 0. Elapsed host/device zero times are informational only.
use super::driver::{Buffer, Context};
use super::resident_state::zero_ranges;
use crate::kernels::session_zero::Mode;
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
    Ok(json!({
        "all_passed": all_passed,
        "arenas": arenas,
        "timing_note": "informational synthetic arena-zero timing; not model prefill or decode",
    }))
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
