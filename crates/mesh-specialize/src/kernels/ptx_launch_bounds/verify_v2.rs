//! Pure verify v2 PTX entry launch bounds.

use anyhow::{Result, anyhow, ensure};

/// Registers the partial entry may use; the op check rejects any spill below it.
pub(crate) const MAX_REGISTERS: u32 = 232;

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    let directives = format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n");
    for name in [
        "fp8_kv_verify_v2_kernel",
        "fp8_kv_verify_v2_kernel_position",
        "fp8_kv_verify_vector_kernel",
        "fp8_kv_verify_vector_kernel_position",
        "fp8_kv_verify_vector_hoist_position",
    ] {
        let Some(start) = result.find(&format!(".entry {name}(")) else {
            continue;
        };
        let end = start
            + result[start..]
                .find(')')
                .ok_or_else(|| anyhow!("unterminated {name} PTX entry"))?
            + 1;
        let body = end
            + result[end..]
                .find('{')
                .ok_or_else(|| anyhow!("missing {name} PTX body"))?;
        let header = result[end..body]
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default().trim())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if header.contains(".maxntid") || header.contains(".maxnreg") {
            ensure!(
                header.trim() == directives.trim(),
                "unexpected launch bounds for {name}"
            );
        } else {
            result.to_mut().insert_str(end, &directives);
        }
    }
    Ok(result)
}
