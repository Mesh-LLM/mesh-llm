//! Pure launch bounds for the producer-warp FP8 128x256 mainloop entry.

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNEL: &str = "fp8_gemm_tail_partial_producer";
/// Eight consumer warps plus one producer warp.
pub(crate) const THREADS: u32 = 288;
/// Nine warps put three on one SM sub-partition (16,384 registers): 3 * 32 * 168 fits, 176
/// does not (CUDA 701 at 224 in `stream-prefill-tma-ws-20261010`). NInfer's entry uses 166.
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
    // Compiler comments (`// @name`) may follow the parameter list.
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
    fn producer_entry_gets_bounds_once_when_prepared_twice() {
        // Given: the producer entry, an unrelated entry and a conflicting header.
        let raw = ".entry fp8_gemm_tail_partial_producer(\n.param .u64 a\n) // @producer\n{ ret; }\n.entry x() { ret; }";
        // When: bounds are applied, then applied again.
        let once = launch_bounds(raw).unwrap().into_owned();
        let twice = launch_bounds(&once).unwrap().into_owned();
        // Then: one 288-thread / 168-register header, other entries untouched, junk rejected.
        assert!(once.contains(")\n.maxntid 288, 1, 1\n.maxnreg 168\n // @producer\n{ ret; }"));
        assert_eq!(once, twice);
        assert!(once.ends_with(".entry x() { ret; }"));
        assert!(launch_bounds(".entry fp8_gemm_tail_partial_producer() .maxnreg 64 { }").is_err());
        assert!(launch_bounds(".entry fp8_gemm_tail_partial_producer(").is_err());
        assert!(matches!(
            launch_bounds(".entry y() {}").unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
    }
}
