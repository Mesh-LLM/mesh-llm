//! Static entry budget for the 16-warp r128 gate/up SwiGLU entries.

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNEL: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16";
/// Static-K (5,120) form of `KERNEL` (`MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER`), same budget.
pub(crate) const NINFER_KERNEL: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120";
pub(crate) const THREADS: u32 = 512;
/// One 512-thread CTA per SM: 512 * 128 = 65,536 registers (NInfer's M128N128 entry uses 124).
pub(crate) const MAX_REGISTERS: u32 = 128;

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let bounded = entry_bounds(ptx, KERNEL)?;
    Ok(match entry_bounds(&bounded, NINFER_KERNEL)? {
        std::borrow::Cow::Borrowed(_) => bounded,
        std::borrow::Cow::Owned(result) => result.into(),
    })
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
            "unexpected launch bounds for {kernel}"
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
    fn w16_bounds_leave_the_r128_entry_unchanged() {
        // Given the w16 entry beside the 256-thread r128 entry, when prepared,
        let control = ".entry nvfp4_a4_swiglu_prefill_t128ldm_r128() { ret; }";
        let raw = format!(".entry {KERNEL}(\n.param .u64 a\n)\n{{ ret; }}\n{control}");
        let prepared = launch_bounds(&raw).unwrap().into_owned();
        // then only w16 gains bounds and preparing again is inert.
        assert!(prepared.contains(")\n.maxntid 512, 1, 1\n.maxnreg 128\n\n{ ret; }"));
        assert!(prepared.ends_with(control));
        assert_eq!(launch_bounds(&prepared).unwrap(), prepared);
    }

    #[test]
    fn ninfer_entry_gets_the_same_bounds_and_leaves_the_default_bytes() {
        // Given the default w16 entry and its static-K form, when prepared,
        let default = format!(".entry {KERNEL}(\n.param .u64 a\n)\n{{ ret; }}\n");
        let ninfer = format!(".entry {NINFER_KERNEL}(\n.param .u64 a\n)\n{{ ret; }}\n");
        let both = launch_bounds(&format!("{default}{ninfer}"))
            .unwrap()
            .into_owned();
        // then each gains the w16 bounds, the default exactly as when prepared alone,
        let alone = launch_bounds(&default).unwrap().into_owned();
        assert!(both.starts_with(&alone));
        assert_eq!(
            both[alone.len()..],
            format!(
                ".entry {NINFER_KERNEL}(\n.param .u64 a\n)\n.maxntid 512, 1, 1\n.maxnreg 128\n\n{{ ret; }}\n"
            )
        );
        // and preparing again is inert.
        assert_eq!(launch_bounds(&both).unwrap(), both);
    }
}
