use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL";
#[cfg(target_os = "linux")]
pub(crate) const V2_KERNELS: [&str; 2] = [
    "attention_split_fine_fp8_v2",
    "attention_split_fine_fp8_v2_position",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kernel {
    V1,
    V2,
}

impl Kernel {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::V1),
            Some(value) => match value.to_str() {
                Some("v1") => Ok(Self::V1),
                Some("v2") => Ok(Self::V2),
                Some(other) => bail!("{ENV} must be v1 or v2 (found {other:?})"),
                None => bail!("{ENV} must be Unicode v1 or v2"),
            },
        }
    }

    pub(crate) fn uses_v2(self, rows: usize, past: usize, fine: bool) -> bool {
        self == Self::V2 && fine && (2..=8).contains(&rows) && past > 0
    }

    pub(crate) fn graph_admits(self, rows: usize, past: usize, fine: bool) -> bool {
        !(self == Self::V2 && fine && (2..=8).contains(&rows) && past == 0)
    }

    pub(crate) fn capture_past(self, rows: usize, past: usize, fine: bool) -> usize {
        usize::from(self.uses_v2(rows, past, fine))
    }

    #[cfg(target_os = "linux")]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }
}

fn fixed_selection(
    selected: &OnceLock<Result<Kernel, String>>,
    read: impl FnOnce() -> Result<Kernel>,
) -> Result<Kernel> {
    match selected.get_or_init(|| read().map_err(|error| error.to_string())) {
        Ok(kernel) => Ok(*kernel),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn from_env() -> Result<Kernel> {
    static SELECTED: OnceLock<Result<Kernel, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        Kernel::parse(std::env::var_os(ENV).as_deref())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_explicit_controls_keep_v1() {
        assert_eq!(Kernel::parse(None).unwrap(), Kernel::V1);
        assert_eq!(Kernel::parse(Some(OsStr::new("v1"))).unwrap(), Kernel::V1);
        assert_eq!(Kernel::parse(Some(OsStr::new("v2"))).unwrap(), Kernel::V2);
    }

    #[test]
    fn v2_admits_only_nonzero_past_fine_verify() {
        for rows in [1, 2, 5, 8, 9, 2048] {
            for past in [0, 1, 32767] {
                for fine in [false, true] {
                    assert!(!Kernel::V1.uses_v2(rows, past, fine));
                    assert_eq!(
                        Kernel::V2.uses_v2(rows, past, fine),
                        fine && (2..=8).contains(&rows) && past > 0
                    );
                }
            }
        }
    }

    #[test]
    fn graph_capture_keeps_the_selected_position_kernel() {
        for rows in [2, 5, 8] {
            assert!(!Kernel::V2.graph_admits(rows, 0, true));
            for past in [1, 31, 32767] {
                assert!(Kernel::V2.graph_admits(rows, past, true));
                let captured = Kernel::V2.capture_past(rows, past, true);
                assert!(Kernel::V2.uses_v2(rows, captured, true));
            }
        }
        assert!(Kernel::V1.graph_admits(5, 0, true));
        assert_eq!(Kernel::V1.capture_past(5, 32767, true), 0);
        assert!(Kernel::V2.graph_admits(1, 0, true));
        assert!(Kernel::V2.graph_admits(5, 0, false));
    }

    #[test]
    fn invalid_values_fail_closed() {
        for value in ["", "V2", "v2 ", "on", "off", "v3"] {
            assert!(Kernel::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_values_fail_closed() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Kernel::parse(Some(OsStr::from_bytes(b"v2\xff"))).is_err());
    }

    #[test]
    fn first_selection_is_process_fixed() {
        let cache = OnceLock::new();
        assert_eq!(
            fixed_selection(&cache, || Ok(Kernel::V2)).unwrap(),
            Kernel::V2
        );
        assert_eq!(
            fixed_selection(&cache, || panic!("selector reread")).unwrap(),
            Kernel::V2
        );
    }

    #[test]
    fn failed_selection_remains_failed() {
        let cache = OnceLock::new();
        assert!(fixed_selection(&cache, || Kernel::parse(Some(OsStr::new("junk")))).is_err());
        assert!(fixed_selection(&cache, || panic!("failed selector reread")).is_err());
    }
}
