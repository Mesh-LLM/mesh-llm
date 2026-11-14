//! Static entry budget for the 384-thread warp-specialized NVFP4 TMA prefill entries
//! (`MESH_SPECIALIZE_NVFP4_TMA_WS`). Both run NInfer's 40/232 `setmaxnreg` split, so the entry
//! must be compiled for three warps per SM sub-partition: `.maxntid 384` plus `.maxnreg 168`
//! (3 * 32 * 168 = 16,128 of 16,384 registers). `just specialize-ptx` writes the same header;
//! older bundles that carry only the `.maxnreg 168` line are completed here.

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNELS: [&str; 4] = [
    "nvfp4_a4_swiglu_prefill_tma_ws",
    "nvfp4_a4_linear_add_prefill_tma_ws",
    "nvfp4_a4_swiglu_prefill_tma_ws_hint",
    "nvfp4_a4_linear_add_prefill_tma_ws_hint",
];
pub(crate) const THREADS: u32 = 384;
pub(crate) const MAX_REGISTERS: u32 = 168;
/// The header the pre-2026-11-14 `just specialize-ptx` recipe inserted.
const LEGACY: &str = ".maxnreg 168";

pub(crate) fn directives() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.maxnreg {MAX_REGISTERS}")
}

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    for kernel in KERNELS {
        if let std::borrow::Cow::Owned(bounded) = entry_bounds(&result, kernel)? {
            result = std::borrow::Cow::Owned(bounded);
        }
    }
    Ok(result)
}

fn entry_bounds<'a>(ptx: &'a str, kernel: &str) -> Result<std::borrow::Cow<'a, str>> {
    let Some(start) = ptx.find(&format!(".entry {kernel}(")) else {
        return Ok(ptx.into());
    };
    let end = start
        + ptx[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {kernel} PTX entry"))?
        + 1;
    let body = end
        + ptx[end..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {kernel} PTX body"))?;
    let header = ptx[end..body]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let directives = directives();
    if header == directives {
        return Ok(ptx.into());
    }
    ensure!(
        header.is_empty() || header == LEGACY,
        "unexpected launch bounds for {kernel}: {header:?}"
    );
    let mut result = String::with_capacity(ptx.len() + directives.len() + 2);
    result.push_str(&ptx[..end]);
    result.push('\n');
    result.push_str(&directives);
    result.push('\n');
    // Drop the legacy line (and only it); compiler comments stay.
    let rest = &ptx[end..body];
    if header == LEGACY {
        let at = rest
            .find(LEGACY)
            .ok_or_else(|| anyhow!("legacy {kernel} header vanished"))?;
        result.push_str(&rest[..at]);
        result.push_str(&rest[at + LEGACY.len()..]);
    } else {
        result.push_str(rest);
    }
    result.push_str(&ptx[body..]);
    Ok(result.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_entries_get_bounds_once_and_legacy_headers_are_completed() {
        // Given: a raw ws entry, a legacy-capped ws entry, ws2 and an unrelated entry.
        let raw = ".entry nvfp4_a4_swiglu_prefill_tma_ws(\n.param .u64 a\n) // @ws\n{ ret; }\n\
            .entry nvfp4_a4_linear_add_prefill_tma_ws(\n.param .u64 b\n)\n.maxnreg 168\n{ ret; }\n\
            .entry nvfp4_a4_linear_add_prefill_tma_ws2() { ret; }\n.entry x() { ret; }";
        // When: bounds are applied twice.
        let once = launch_bounds(raw).unwrap().into_owned();
        let twice = launch_bounds(&once).unwrap().into_owned();
        // Then: both ws entries carry exactly one full header; others are untouched.
        assert_eq!(once.matches(".maxntid 384, 1, 1\n.maxnreg 168").count(), 2);
        assert_eq!(once.matches(".maxnreg 168").count(), 2);
        assert!(once.contains("// @ws"));
        assert!(once.contains(".entry nvfp4_a4_linear_add_prefill_tma_ws2() { ret; }"));
        assert_eq!(once, twice);
    }

    #[test]
    fn ws_bounds_reject_conflicting_headers() {
        for suffix in ["(", "()", "() .maxnreg 232 { ret; }"] {
            assert!(
                launch_bounds(&format!(".entry nvfp4_a4_swiglu_prefill_tma_ws{suffix}")).is_err()
            );
        }
        assert!(matches!(
            launch_bounds(".entry y() {}").unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
    }
}
