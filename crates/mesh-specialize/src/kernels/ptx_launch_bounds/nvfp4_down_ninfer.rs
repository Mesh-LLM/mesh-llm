//! Launch bounds of the static-K NVFP4 down candidates (`MESH_SPECIALIZE_NVFP4_DOWN_NINFER=on|ua|fold`):
//! NInfer's `__launch_bounds__(256, 1)`. The default `t32ldm_r128` entry stays unbounded.

use anyhow::{Result, anyhow, ensure};

pub(crate) const KERNEL: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408";
pub(crate) const UA_KERNEL: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua";
pub(crate) const FOLD_KERNEL: &str = "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_fold";
pub(crate) const THREADS: u32 = 256;
pub(crate) const MIN_BLOCKS: u32 = 1;

pub(crate) fn directives() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.minnctapersm {MIN_BLOCKS}")
}

pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    for name in [KERNEL, UA_KERNEL, FOLD_KERNEL] {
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
        if header.is_empty() {
            result
                .to_mut()
                .insert_str(end, &format!("\n{}\n", directives()));
        } else {
            ensure!(
                header == directives(),
                "unexpected launch bounds for {name}"
            );
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_get_ninfer_bounds_and_the_default_stays_unbounded() {
        // Given the default r128 entry beside both static-K candidates.
        let default =
            ".entry nvfp4_a4_linear_add_prefill_t32ldm_r128(\n.param .u64 a\n)\n{ ret; }\n";
        let raw = format!(
            "{default}.entry {KERNEL}(\n.param .u64 a\n)\n{{ ret; }}\n.entry {UA_KERNEL}(\n.param .u64 a\n)\n{{ ret; }}\n"
        );
        // When: bounds are applied, twice.
        let prepared = launch_bounds(&raw).unwrap().into_owned();
        // Then: each candidate gains `.maxntid 256, 1, 1` and `.minnctapersm 1` exactly once, the
        // default keeps its bytes, reapplying is inert, and a conflicting header is rejected.
        let bounded = ")\n.maxntid 256, 1, 1\n.minnctapersm 1\n\n{ ret; }\n";
        assert!(prepared.starts_with(default));
        assert!(prepared.contains(&format!(".entry {KERNEL}(\n.param .u64 a\n{bounded}")));
        assert!(prepared.ends_with(&format!(".entry {UA_KERNEL}(\n.param .u64 a\n{bounded}")));
        assert_eq!(launch_bounds(&prepared).unwrap(), prepared);
        assert!(launch_bounds(&format!(".entry {KERNEL}() .maxnreg 64 {{ ret; }}")).is_err());
    }

    #[test]
    fn fold_gets_idempotent_bounds_and_rejects_conflicting_headers() {
        let raw = format!(".entry {FOLD_KERNEL}() {{ ret; }}");
        let prepared = launch_bounds(&raw).unwrap().into_owned();
        assert!(prepared.contains(&directives()));
        assert_eq!(launch_bounds(&prepared).unwrap(), prepared);
        assert!(launch_bounds(&format!(".entry {FOLD_KERNEL}() .maxnreg 64 {{ ret; }}")).is_err());
    }
}
