//! `kv-v-fp16-exact-check` (`prefill-wave3-vf16-20261114`): `MESH_SPECIALIZE_KV_V_FP16=off`
//! vs `on` through the stream attention chain at the model shape (24 Q / 4 KV heads, D256).
//!
//! Per context (2K = 2,048 and 32K = 32,768 positions) both arms append the same BF16 K/V
//! in 2,048-row prefill chunks (`off`: `attention_kv_append`; `on`:
//! `attention_kv_append_v_fp16_guarded`), run every chunk's prompt attention
//! (`attention_prompt_bf16_tiled` vs `_vf16`), then append one decode token and five verify
//! tokens and run their split partials + merges (`attention_split_fine_bf16_v2` vs
//! `_vf16_v2` with `attention_split_reduce_bf16_v2`; rows 2..=5 also through
//! `attention_split_fine_bf16_mma` vs `_vf16_mma` with `fp8_kv_verify_v2_merge`), by value
//! and by device position. Zero tolerance on every BF16/FP32 output word, K cache bytes and
//! V cache bytes (the `on` cache must be the RNE FP16 image of `off`'s BF16 words), plus the
//! guard counter equal to the host count of inexact words. Third way: host FP64 attention
//! (`attention_v2_reference`) on the decode/verify rows.
//!
//! Data: real-shaped (`|v| <= 1` with a model-like spread) BF16, then an adversarial pass
//! with V magnitudes outside FP16 (>= 65536, BF16 subnormal-range values finer than 2^-24):
//! the guard must count each, and the `on` forward must be rejected (not compared). Memory:
//! both arms allocate `capacity * 4 * 256 * 2` bytes per K and per V plane.
use super::driver::{Buffer, Context, Function, Module};
use crate::attention_v_fp16_reference::bf16_to_fp16;
use crate::kernels::kv_v_format::stream_fp16;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

#[path = "kv_v_fp16_trial/chain.rs"]
mod chain;
#[path = "kv_v_fp16_trial/data.rs"]
mod data;
#[path = "kv_v_fp16_trial/round.rs"]
mod round;

const ROW: usize = 4 * 256;
const QUERY_ROW: usize = 24 * 256;
const CHUNK: usize = 2048;
const CONTEXTS: [usize; 2] = [2048, 32_768];
/// Decode + verify rows appended after the prompt (1 decode, then a 5-row verify).
const TAIL: usize = 6;

fn allocate<'c>(ctx: &'c Context, bytes: &[u8]) -> Result<Buffer<'c>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}

/// Arguments are 8-byte slots; the driver reads each parameter's own size.
fn launch(
    function: &Function<'_, '_>,
    [grid, block]: [[u32; 3]; 2],
    shared: u32,
    slots: &[u64],
) -> Result<()> {
    let mut storage = slots.to_vec();
    let mut args: Vec<*mut c_void> = storage
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Each caller packs the exact entry ABI over live same-context allocations that
    // outlive the following synchronize.
    unsafe { function.launch(grid, block, shared, &mut args) }
}

fn mismatches(a: &[u8], b: &[u8], width: usize) -> usize {
    a.chunks_exact(width)
        .zip(b.chunks_exact(width))
        .filter(|(x, y)| x != y)
        .count()
        + a.len().abs_diff(b.len())
}

/// One context, one data set: both arms, every stage. `adversarial` expects rejection.
fn context_case(
    ctx: &Context,
    module: &Module<'_>,
    context: usize,
    adversarial: bool,
) -> Result<Value> {
    let capacity = context + TAIL;
    let inputs = data::Inputs::new(context, adversarial);
    let source = chain::Source::new(ctx, &inputs)?;
    let off = chain::Arm::new(ctx, module, capacity, false)?;
    let on = chain::Arm::new(ctx, module, capacity, true)?;
    let mut prompt = Vec::new();
    for start in (0..context).step_by(CHUNK) {
        let rows = CHUNK.min(context - start);
        let q = allocate(ctx, &data::Inputs::bytes(&inputs.query(start, rows)))?;
        let a = off.prefill(ctx, &source, q.pointer(), [start, rows])?;
        let b = on.prefill(ctx, &source, q.pointer(), [start, rows])?;
        prompt.push(chain::compare_outputs(
            &a,
            &b,
            json!({"past":start,"rows":rows}),
        ));
    }
    let prompt_ok = prompt.iter().all(|p| p["passed"] == true);
    if adversarial {
        let host_inexact = inputs.inexact_v(context);
        let counted = on.inexact()?;
        let caches = off.compare_caches(&on, context)?;
        let guard_ok = counted == u32::try_from(host_inexact)?;
        return Ok(
            json!({"context":context,"data":"adversarial V (|v|>=65536, sub-2^-24 BF16)",
            "host_inexact_v":host_inexact,"guard_counted":counted,"guard_ok":guard_ok,
            "caches":caches,"forward_rejected":counted > 0,
            "prompt_note":"prompt outputs are not compared: the on forward is rejected before commit",
            "all_passed":guard_ok && counted > 0 && caches["passed"] == true}),
        );
    }
    let tail = chain::tail(ctx, module, [&off, &on], (&inputs, &source), context)?;
    let caches = off.compare_caches(&on, capacity)?;
    let counted = on.inexact()?;
    let passed = prompt_ok
        && caches["passed"] == true
        && counted == 0
        && tail.iter().all(|t| t["all_passed"] == true);
    Ok(
        json!({"context":context,"capacity":capacity,"data":"real-shaped BF16, |v| <= 1",
        "kv_bytes_per_plane":{"off":off.plane_bytes(),"on":on.plane_bytes()},
        "prompt_chunks":prompt,"caches":caches,"guard_counted":counted,"tail":tail,
        "all_passed":passed}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for context in CONTEXTS {
        cases.push(context_case(&ctx, &module, context, false)?);
        cases.push(context_case(&ctx, &module, context, true)?);
    }
    let round = round::run(&ctx, &module)?;
    Ok(
        json!({"kind":"kv-v-fp16-exact-check","arithmetic_class":"EXACT","env":stream_fp16::ENV,
        "all_passed":cases.iter().all(|c| c["all_passed"] == true) && round["all_passed"] == true,
        "cases":cases,"round":round,"gpu":ctx.info(),
        "entries":{"append":stream_fp16::APPEND,"prompt":stream_fp16::PROMPT,
            "split":stream_fp16::SPLIT,"mma":stream_fp16::MMA},
        "tolerance":"zero: every BF16/FP32 output word and K cache byte equal; V cache = RNE FP16 image",
        "third_way":"host FP64 attention (attention_v2_reference) on decode/verify rows",
        "scope":"model-shaped attention chain (append, prompt, decode, verify, merge) on synthetic data; not model prefill/decode timing"}),
    )
}

/// RNE FP16 image of a BF16 V plane (host oracle, independent of the device conversion).
fn fp16_image(bf16: &[u8]) -> Vec<u8> {
    bf16.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|w| bf16_to_fp16(u16::from_le_bytes(*w)).to_le_bytes())
        .collect()
}
