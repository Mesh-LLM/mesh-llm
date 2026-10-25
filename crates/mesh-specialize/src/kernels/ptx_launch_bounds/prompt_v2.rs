//! Pure prompt v2 PTX entry launch bounds.

use anyhow::{Result, anyhow, ensure};
use std::borrow::Cow;

pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_v2_k_rotated";
pub(crate) const MAX_REGISTERS: u32 = 249;

pub(crate) fn launch_bounds(ptx: &str) -> Result<Cow<'_, str>> {
    let mut result = Cow::Borrowed(ptx);
    let entry = format!(".entry {KERNEL}(");
    let Some(start) = result.find(&entry) else {
        return Ok(result);
    };
    let end = start
        + result[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {KERNEL} PTX entry"))?
        + 1;
    let body = end
        + result[end..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {KERNEL} PTX body"))?;
    let directives = format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n");
    let header = result[end..body]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if header.contains(".maxntid") || header.contains(".maxnreg") {
        ensure!(
            header.trim() == directives.trim(),
            "unexpected launch bounds for {KERNEL}"
        );
    } else {
        result.to_mut().insert_str(end, &directives);
    }
    Ok(result)
}
