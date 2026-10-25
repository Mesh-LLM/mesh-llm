//! Pure prompt v3 PTX entry launch bounds.

use anyhow::{Result, anyhow};

pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_v3_k_rotated";
/// At v2's 249 the v3 producer spills 24 B (ptxas sm_120a); 255 is spill-free. Occupancy is
/// one CTA per SM at both caps (256 threads x 249 already exceeds half the register file).
pub(crate) const MAX_REGISTERS: u32 = 255;

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let entry = format!(".entry {KERNEL}(");
    let Some(start) = ptx.find(&entry) else {
        return Ok(ptx.into());
    };
    let close = start
        + ptx[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {KERNEL} PTX entry"))?
        + 1;
    let body = close
        + ptx[close..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {KERNEL} PTX body"))?;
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
