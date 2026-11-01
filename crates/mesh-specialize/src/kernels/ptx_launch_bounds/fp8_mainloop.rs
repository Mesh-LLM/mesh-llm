//! Pure launch bounds for the producer-warp FP8 mainloop entries (128x256 tail and t64r128).

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNEL: &str = KERNELS[0];
/// Every producer-warp FP8 entry; each gets the same 288-thread / 168-register header.
pub(crate) const KERNELS: [&str; 4] = [
    "fp8_gemm_tail_partial_producer",
    "fp8_a8_prefill_tma_mxf8_producer",
    "fp8_a8_prefill_tma_mxf8_pair_producer",
    "fp8_a8_prefill_tma_mxf8_triple_producer",
];
/// Eight consumer warps plus one producer warp.
pub(crate) const THREADS: u32 = 288;
/// Nine warps put three on one SM sub-partition (16,384 registers): 3 * 32 * 168 fits, 176
/// does not (CUDA 701 at 224 in `stream-prefill-tma-ws-20261010`). NInfer's entry uses 166.
pub(crate) const MAX_REGISTERS: u32 = 168;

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

    #[test]
    fn t64_producer_entries_get_bounds() {
        // Given: the 128x256 producer and the t64r128 pair producer in one module.
        let raw = ".entry fp8_gemm_tail_partial_producer(\n.param .u64 a\n)\n{ ret; }\n.entry fp8_a8_prefill_tma_mxf8_pair_producer(\n.param .u64 b\n)\n{ ret; }";
        // When: bounds are applied.
        let bounded = launch_bounds(raw).unwrap().into_owned();
        // Then: both entries carry the header, and the transform is idempotent.
        assert_eq!(
            bounded.matches(".maxntid 288, 1, 1\n.maxnreg 168").count(),
            2
        );
        assert_eq!(launch_bounds(&bounded).unwrap(), bounded);
    }
}
