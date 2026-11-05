//! Pure prompt v3 PTX entry launch bounds.

use anyhow::{Result, anyhow};

pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_v3_k_rotated";
/// At v2's 249 the v3 producer spills 24 B (ptxas sm_120a); 255 is spill-free. Occupancy is
/// one CTA per SM at both caps (256 threads x 249 already exceeds half the register file).
pub(crate) const MAX_REGISTERS: u32 = 255;
/// `MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO` entry: v3 with vector global I/O, same budget.
pub(crate) const VECTOR_IO_KERNEL: &str = "attention_prompt_fp8_mma_v3_k_rotated_vio";
/// `MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP` entry: vio with hoisted full/fringe loops, same budget.
pub(crate) const SPLIT_LOOP_KERNEL: &str = "attention_prompt_fp8_mma_v3_k_rotated_vio_split";

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    bound(ptx, KERNEL)
}

pub(crate) fn vector_io_launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    bound(ptx, VECTOR_IO_KERNEL)
}

pub(crate) fn split_loop_launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    bound(ptx, SPLIT_LOOP_KERNEL)
}

fn bound<'a>(ptx: &'a str, kernel: &str) -> Result<std::borrow::Cow<'a, str>> {
    let entry = format!(".entry {kernel}(");
    let Some(start) = ptx.find(&entry) else {
        return Ok(ptx.into());
    };
    let close = start
        + ptx[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {kernel} PTX entry"))?
        + 1;
    let body = close
        + ptx[close..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {kernel} PTX body"))?;
    if ptx[close..body].contains(".maxnreg") {
        return Ok(ptx.into());
    }
    let mut result = ptx.to_owned();
    result.insert_str(
        close,
        &format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n"),
    );
    Ok(result.into())
}
