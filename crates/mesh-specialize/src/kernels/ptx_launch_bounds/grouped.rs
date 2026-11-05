//! Pure grouped PTX entry launch bounds.

use anyhow::{Result, anyhow, ensure};

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    for (name, blocks) in [
        ("fp8_kv_grouped_mma_kernel", 1),
        ("fp8_kv_grouped_mma_kernel_position", 1),
        ("fp8_kv_grouped_mma_decode", 2),
        ("fp8_kv_grouped_mma_decode_position", 2),
        ("fp8_kv_grouped_mma_decode_warp", 2),
        ("fp8_kv_grouped_mma_decode_warp_position", 2),
        ("fp8_kv_grouped_mma_canonical", 2),
        ("fp8_kv_grouped_mma_canonical_position", 2),
    ] {
        let entry = format!(".entry {name}(");
        let Some(start) = result.find(&entry) else {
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
        let directives = format!("\n.maxntid 256, 1, 1\n.minnctapersm {blocks}\n");
        let header = result[end..body]
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default().trim())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if header.contains(".maxntid") || header.contains(".minnctapersm") {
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
