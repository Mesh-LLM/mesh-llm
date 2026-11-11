//! Opt-in launch bounds of the default 256-thread FP8 prefill TMA entries
//! (`MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`, default `off`): `.maxntid 256, 1, 1` and
//! `.minnctapersm 1`. These entries take 74,816 B of dynamic shared, so they already run one CTA
//! per SM and the header costs no occupancy; it lets ptxas spend registers on load-to-MMA
//! distance (78 -> 93 registers, 0 spill, median LDSM-to-QMMA distance 5 -> 17 on the pair).
//! The producer entries keep their own `fp8_mainloop` headers.

use anyhow::{Result, anyhow, ensure};

#[cfg(any(test, target_os = "linux"))]
pub(crate) const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_BOUNDS";
pub(crate) const KERNELS: [&str; 3] = [
    "fp8_a8_prefill_tma_mxf8",
    "fp8_a8_prefill_tma_mxf8_pair",
    "fp8_a8_prefill_tma_mxf8_triple",
];
/// Opt-in entries that share the pair's geometry and take the same header but are not part of
/// the `fp8-prefill-bounds-check` inventory (whose shapes index [`KERNELS`]): the
/// `MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT` pair, so a bounds-on wait-hint A/B compares like with like.
pub(crate) const EXTRA_KERNELS: [&str; 1] = ["fp8_a8_prefill_tma_mxf8_pair_wait_hint"];
pub(crate) const THREADS: u32 = 256;
pub(crate) const MIN_BLOCKS: u32 = 1;

pub(crate) fn directives() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.minnctapersm {MIN_BLOCKS}")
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

/// Inserts the header into each present entry when `enabled`; otherwise returns `ptx` as is.
pub(crate) fn launch_bounds(ptx: &str, enabled: bool) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    if !enabled {
        return Ok(result);
    }
    for name in KERNELS.iter().chain(&EXTRA_KERNELS) {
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
    use std::ffi::OsStr;

    fn module() -> String {
        let mut raw = String::new();
        for name in KERNELS.iter().chain(&[
            "fp8_a8_prefill_tma_mxf8_pair_producer",
            "fp8_a8_prefill_tma_mxf8_t64r64",
        ]) {
            raw.push_str(&format!(
                ".visible .entry {name}(\n.param .u64 a\n) // @{name}\n{{ ret; }}\n"
            ));
        }
        raw
    }

    #[test]
    fn off_leaves_every_byte() {
        // Given the three entries and two neighbors, when bounds are off, then nothing changes.
        let raw = module();
        assert!(matches!(
            launch_bounds(&raw, false).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        // Off never inspects headers, so even a conflicting one passes through.
        let wrong = ".entry fp8_a8_prefill_tma_mxf8() .maxnreg 64 { ret; }";
        assert_eq!(launch_bounds(wrong, false).unwrap(), wrong);
    }

    #[test]
    fn on_bounds_exactly_the_three_entries_once() {
        // Given the three entries and two neighbors whose names extend them.
        let raw = module();
        // When bounds are applied, twice.
        let bounded = launch_bounds(&raw, true).unwrap().into_owned();
        // Then each of the three gains the header once, neighbors keep their bytes, reapplying
        // is inert.
        for name in KERNELS {
            assert!(bounded.contains(&format!(
                ".entry {name}(\n.param .u64 a\n)\n{}\n // @{name}\n{{",
                directives()
            )));
        }
        assert_eq!(
            bounded
                .matches(".maxntid 256, 1, 1\n.minnctapersm 1")
                .count(),
            3
        );
        assert!(bounded.ends_with(
            ".entry fp8_a8_prefill_tma_mxf8_t64r64(\n.param .u64 a\n) // @fp8_a8_prefill_tma_mxf8_t64r64\n{ ret; }\n"
        ));
        assert!(bounded.contains("_pair_producer(\n.param .u64 a\n) // @"));
        assert_eq!(launch_bounds(&bounded, true).unwrap(), bounded);
    }

    #[test]
    fn on_bounds_the_extra_wait_hint_entry_once() {
        // Given the wait-hint entry, which is outside the GPU check inventory.
        let name = EXTRA_KERNELS[0];
        let raw = format!(".visible .entry {name}(\n.param .u64 a\n) // @{name}\n{{ ret; }}\n");
        // When bounds are applied, twice, then it gains the header once and reapplying is inert.
        let bounded = launch_bounds(&raw, true).unwrap().into_owned();
        assert_eq!(bounded.matches(&directives()).count(), 1);
        assert_eq!(launch_bounds(&bounded, true).unwrap(), bounded);
        assert!(!KERNELS.contains(&name));
        assert_eq!(launch_bounds(&raw, false).unwrap(), raw);
    }

    #[test]
    fn on_rejects_conflicting_and_malformed_headers() {
        for raw in [
            ".entry fp8_a8_prefill_tma_mxf8_pair() .maxnreg 64 { ret; }",
            ".entry fp8_a8_prefill_tma_mxf8_triple()\n.maxntid 288, 1, 1\n.minnctapersm 1\n{ }",
            ".entry fp8_a8_prefill_tma_mxf8(",
            ".entry fp8_a8_prefill_tma_mxf8()",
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
