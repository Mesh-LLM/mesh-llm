//! Process-fixed benchmark clock-ramp experiment, disabled by default.
use anyhow::{Result, ensure};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US";

#[cfg(target_os = "linux")]
pub(crate) fn current() -> Result<Option<u64>> {
    static VALUE: OnceLock<Result<Option<u64>, String>> = OnceLock::new();
    match VALUE.get_or_init(|| {
        let value = match std::env::var(ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.to_string()),
        };
        parse(value.as_deref()).map_err(|error| error.to_string())
    }) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow::anyhow!(error.clone())),
    }
}

fn parse(value: Option<&str>) -> Result<Option<u64>> {
    let Some(value) = value.filter(|value| *value != "off") else {
        return Ok(None);
    };
    ensure!(
        !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
        "{ENV} must be off or an integer in 1..=20000 microseconds"
    );
    let duration: u64 = value.parse()?;
    ensure!(
        (1..=20_000).contains(&duration),
        "{ENV} must be off or an integer in 1..=20000 microseconds"
    );
    Ok(Some(duration))
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn unset_and_off_disable_clock_lead() {
        assert_eq!(parse(None).unwrap(), None);
        assert_eq!(parse(Some("off")).unwrap(), None);
    }

    #[test]
    fn accepts_microseconds_in_inclusive_bounds() {
        for duration in [1, 2_160, 20_000] {
            assert_eq!(parse(Some(&duration.to_string())).unwrap(), Some(duration));
        }
    }

    #[test]
    fn rejects_out_of_range_and_malformed_durations() {
        for value in ["0", "20001", "garbage", "", "+1", " 1", "1 ", "1.0", "OFF"] {
            assert!(parse(Some(value)).is_err(), "accepted {value:?}");
        }
    }
}
