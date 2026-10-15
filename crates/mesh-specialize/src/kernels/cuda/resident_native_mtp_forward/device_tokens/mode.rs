use anyhow::{Result, bail};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_MTP_TEACHER_SEED";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) enum TokenMode {
    Host,
    HostSeedDeviceSuffix,
    DeviceSeed,
}

impl TokenMode {
    pub(in crate::kernels::cuda) const fn uses_chain(self) -> bool {
        match self {
            Self::Host => false,
            Self::HostSeedDeviceSuffix | Self::DeviceSeed => true,
        }
    }

    pub(in crate::kernels::cuda) const fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::HostSeedDeviceSuffix => "host-seed-device-suffix",
            Self::DeviceSeed => "device-seed",
        }
    }
}

fn parse_teacher_seed(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
    }
}

fn select(device_tokens: bool, teacher_seed: bool) -> TokenMode {
    match (device_tokens, teacher_seed) {
        (false, _) => TokenMode::Host,
        (true, false) => TokenMode::HostSeedDeviceSuffix,
        (true, true) => TokenMode::DeviceSeed,
    }
}

pub(in crate::kernels::cuda::resident_native_mtp_forward) fn current() -> Result<TokenMode> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let teacher_seed = VALUE
        .get_or_init(|| match std::env::var(ENV) {
            Ok(value) => parse_teacher_seed(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => {
                parse_teacher_seed(None).map_err(|error| error.to_string())
            }
            Err(error) => Err(format!("{ENV}: {error}")),
        })
        .clone()
        .map_err(anyhow::Error::msg)?;
    Ok(select(super::enabled()?, teacher_seed))
}

#[cfg(test)]
mod tests {
    use super::{TokenMode, parse_teacher_seed, select};

    #[test]
    fn default_keeps_host_seed_and_recursive_device_suffix() {
        let device_tokens = super::super::parse(None).unwrap();
        let teacher_seed = parse_teacher_seed(None).unwrap();

        let mode = select(device_tokens, teacher_seed);

        assert_eq!(mode, TokenMode::HostSeedDeviceSuffix);
    }

    #[test]
    fn selectors_cover_all_explicit_combinations() {
        let cases = [
            ("off", "off", TokenMode::Host),
            ("off", "on", TokenMode::Host),
            ("on", "off", TokenMode::HostSeedDeviceSuffix),
            ("on", "on", TokenMode::DeviceSeed),
        ];

        for (device, teacher, expected) in cases {
            let mode = select(
                super::super::parse(Some(device)).unwrap(),
                parse_teacher_seed(Some(teacher)).unwrap(),
            );

            assert_eq!(mode, expected);
        }
    }

    #[test]
    fn invalid_teacher_value_cannot_select_even_the_host_mode() {
        for value in ["", "ON", "true", "1", "off "] {
            let result = parse_teacher_seed(Some(value)).map(|teacher| select(false, teacher));

            assert!(result.is_err(), "{value:?}");
        }
    }

    #[test]
    fn both_device_modes_require_request_completion() {
        let modes = [
            TokenMode::Host,
            TokenMode::HostSeedDeviceSuffix,
            TokenMode::DeviceSeed,
        ];

        let guarded = modes.map(TokenMode::uses_chain);

        assert_eq!(guarded, [false, true, true]);
    }
}
