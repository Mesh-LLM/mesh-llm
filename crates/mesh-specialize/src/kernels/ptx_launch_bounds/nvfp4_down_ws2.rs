//! Static entry budget for the eleven-consumer NVFP4 down TMA candidate.

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNEL: &str = "nvfp4_a4_linear_add_prefill_tma_ws2";
pub(crate) const THREADS: u32 = 384;
#[cfg(target_os = "linux")]
pub(crate) const SHARED_BYTES: u32 = 87_104;
/// Three warps per 16,384-register SM partition: 3 * 32 * 168 = 16,128.
/// No setmaxnreg: the consumer working set must fit this static entry allocation.
pub(crate) const MAX_REGISTERS: u32 = 168;

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let Some(start) = ptx.find(&format!(".entry {KERNEL}(")) else {
        return Ok(ptx.into());
    };
    let end = start
        + ptx[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {KERNEL} PTX entry"))?
        + 1;
    let body = end
        + ptx[end..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {KERNEL} PTX body"))?;
    let directives = format!("\n.maxntid {THREADS}, 1, 1\n.maxnreg {MAX_REGISTERS}\n");
    let header = ptx[end..body]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if !header.is_empty() {
        ensure!(
            header == directives.trim(),
            "unexpected launch bounds for {KERNEL}"
        );
        return Ok(ptx.into());
    }
    let mut result = ptx.to_owned();
    result.insert_str(end, &directives);
    Ok(result.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws2_bounds_leave_old_entries_unchanged() {
        // Given: ws2 beside both existing down entries and a compiler comment.
        let controls = ".entry nvfp4_a4_linear_add_prefill_tma_ldm() { ret; }\n.entry nvfp4_a4_linear_add_prefill_tma_ws() .maxnreg 168 { ret; }";
        let raw = format!(".entry {KERNEL}(\n.param .u64 a\n) // @ws2\n{{ ret; }}\n{controls}");
        // When: the entry-local transform runs.
        let prepared = launch_bounds(&raw).unwrap().into_owned();
        // Then: only ws2 gains bounds, and preparing a prepared module is inert.
        assert!(prepared.contains(")\n.maxntid 384, 1, 1\n.maxnreg 168\n // @ws2\n{ ret; }"));
        assert!(prepared.ends_with(controls));
        assert_eq!(launch_bounds(&prepared).unwrap(), prepared);
    }

    #[test]
    fn ws2_bounds_reject_conflicting_or_incomplete_headers() {
        // Given malformed headers, when prepared, then fail instead of capping another entry.
        for suffix in ["(", "()", "() .maxnreg 64 { ret; }"] {
            assert!(launch_bounds(&format!(".entry {KERNEL}{suffix}")).is_err());
        }
    }
}
