//! Opt-in launch bounds of two more default prefill entries
//! (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS=on`, default `off`), each `.maxntid 256, 1, 1` plus:
//! - `nvfp4_a4_linear_add_prefill_t32ldm_r128` (the default NVFP4 down): `.minnctapersm 1`.
//!   72 -> 90 registers, 0 spill, median LDSM-to-OMMA distance 6 -> 12 (NInfer's 12); its
//!   40x4 grid at 106 rows already runs 1 CTA/SM.
//! - `fp8_a8_swiglu_prefill_mxf8`: `.minnctapersm 2`, keeping two 49,152 B static-shared CTAs
//!   per SM possible (72 -> 95 registers, 0 spill, median 6 -> 11; 95 x 256 x 2 = 48,640).
//!
//! The static-K `_k17408` / `_ua` down entries keep their `nvfp4_down_ninfer` header.

use anyhow::{Result, anyhow, ensure};

#[cfg(any(test, target_os = "linux"))]
pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS";
pub(crate) const THREADS: u32 = 256;
/// `(entry, .minnctapersm)` of every entry the flag bounds.
pub(crate) const KERNELS: [(&str, u32); 2] = [
    ("nvfp4_a4_linear_add_prefill_t32ldm_r128", 1),
    ("fp8_a8_swiglu_prefill_mxf8", 2),
];

pub(crate) fn directives(min_blocks: u32) -> String {
    format!(".maxntid {THREADS}, 1, 1\n.minnctapersm {min_blocks}")
}

/// `off` (default when unset) or `on`; non-Unicode and every other value are errors.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn parse(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("off")) => Ok(false),
        Some(Some("on")) => Ok(true),
        Some(other) => anyhow::bail!("{ENV} must be Unicode off or on, got {other:?}"),
    }
}

/// The process-fixed flag, read once for every module load.
#[cfg(target_os = "linux")]
pub(crate) fn process_flag() -> Result<bool> {
    static VALUE: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Inserts each present entry's header when `enabled`; otherwise returns `ptx` as is.
pub(crate) fn launch_bounds(ptx: &str, enabled: bool) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    if !enabled {
        return Ok(result);
    }
    for (name, min_blocks) in KERNELS {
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
        let expected = directives(min_blocks);
        if header.is_empty() {
            result.to_mut().insert_str(end, &format!("\n{expected}\n"));
        } else {
            ensure!(header == expected, "unexpected launch bounds for {name}");
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    const NEIGHBORS: [&str; 4] = [
        "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408",
        "nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua",
        "fp8_a8_swiglu_prefill",
        "fp8_a8_swiglu_prefill_tma_mxf8",
    ];

    fn entry(name: &str) -> String {
        format!(".visible .entry {name}(\n.param .u64 a\n) // @{name}\n{{ ret; }}\n")
    }

    fn module() -> String {
        KERNELS
            .iter()
            .map(|(name, _)| *name)
            .chain(NEIGHBORS)
            .map(entry)
            .collect()
    }

    #[test]
    fn off_leaves_every_byte() {
        // Given both entries and their neighbors, when bounds are off, then nothing changes.
        let raw = module();
        assert!(matches!(
            launch_bounds(&raw, false).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        // Off never inspects headers, so even a conflicting one passes through.
        let wrong = ".entry fp8_a8_swiglu_prefill_mxf8() .maxnreg 64 { ret; }";
        assert_eq!(launch_bounds(wrong, false).unwrap(), wrong);
    }

    #[test]
    fn on_bounds_exactly_the_two_entries_once() {
        // Given both entries and neighbors whose names extend or prefix them.
        let raw = module();
        // When bounds are applied, twice.
        let bounded = launch_bounds(&raw, true).unwrap().into_owned();
        // Then each entry gains its own header once, every neighbor keeps its bytes, and
        // reapplying is inert.
        for (name, min_blocks) in KERNELS {
            assert!(bounded.contains(&format!(
                ".entry {name}(\n.param .u64 a\n)\n{}\n // @{name}\n{{",
                directives(min_blocks)
            )));
        }
        assert_eq!(bounded.matches(".maxntid").count(), 2);
        assert_eq!(bounded.matches(".minnctapersm 1").count(), 1);
        assert_eq!(bounded.matches(".minnctapersm 2").count(), 1);
        for name in NEIGHBORS {
            assert!(bounded.contains(&entry(name)), "{name}");
        }
        assert_eq!(launch_bounds(&bounded, true).unwrap(), bounded);
    }

    #[test]
    fn on_rejects_conflicting_and_malformed_headers() {
        for raw in [
            ".entry nvfp4_a4_linear_add_prefill_t32ldm_r128() .maxnreg 64 { ret; }",
            // Each entry's header must match its own block count, not the other's.
            ".entry fp8_a8_swiglu_prefill_mxf8()\n.maxntid 256, 1, 1\n.minnctapersm 1\n{ }",
            ".entry nvfp4_a4_linear_add_prefill_t32ldm_r128()\n.maxntid 256, 1, 1\n.minnctapersm 2\n{ }",
            ".entry fp8_a8_swiglu_prefill_mxf8(",
            ".entry fp8_a8_swiglu_prefill_mxf8()",
        ] {
            assert!(launch_bounds(raw, true).is_err(), "{raw}");
        }
    }

    #[test]
    fn parser_is_strict_off_or_on() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for junk in ["", "1", "true", "ON", "Off", " on", "on "] {
            assert!(parse(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse(Some(OsStr::from_bytes(b"o\xffn"))).is_err());
        }
    }
}
