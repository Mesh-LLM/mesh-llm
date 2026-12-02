use anyhow::{Result, bail, ensure};
use std::ffi::OsStr;

pub(crate) const FC_ENV: &str = "MESH_SPECIALIZE_MTP_Q8_FC_PREFILL";
pub(crate) const KV_ENV: &str = "MESH_SPECIALIZE_MTP_Q8_KV_PREFILL";
pub(crate) const FC_WIDE: &str = "native_mtp_q8_fc_r64t128";
pub(crate) const FC_K64: &str = "native_mtp_q8_fc_r64t128_k64";
pub(crate) const FC_VECTOR: &str = "native_mtp_q8_fc_vector_k64";
pub(crate) const FC_MMA: &str = "native_mtp_q8_fc_mma";
pub(crate) const KV_PAIR: &str = "native_mtp_q8_kv_c128_pair";
pub(crate) const KV_MMA: &str = "native_mtp_q8_kv_mma";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Fc {
    Window,
    R64T128,
    R64T128K64,
    Vector2048,
    Mma,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kv {
    Window,
    C128Pair,
    Mma,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Choices {
    pub(crate) fc: Fc,
    pub(crate) kv: Kv,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Launch {
    pub(crate) entry: &'static str,
    pub(crate) grid: [u32; 3],
}

fn value<'a>(input: Option<&'a OsStr>, env: &str) -> Result<Option<&'a str>> {
    input
        .map(|word| {
            word.to_str()
                .ok_or_else(|| anyhow::anyhow!("{env} must be Unicode"))
        })
        .transpose()
}

impl Choices {
    /// Both projections on the explicit `window` control instead of the default MMA schedules.
    pub(crate) const WINDOW: Self = Self {
        fc: Fc::Window,
        kv: Kv::Window,
    };
    /// Both projections on the wide entries (R64T128 FC, C128 paired K/V) for 6..=2048
    /// rows; selected by `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=on` for KV-only
    /// draft prefill chunks regardless of the two selectors above.
    pub(crate) const WIDE: Self = Self {
        fc: Fc::R64T128,
        kv: Kv::C128Pair,
    };

    fn parse(fc: Option<&OsStr>, kv: Option<&OsStr>) -> Result<Self> {
        let fc = match value(fc, FC_ENV)? {
            Some("window") => Fc::Window,
            Some("r64t128") => Fc::R64T128,
            Some("r64t128-k64") => Fc::R64T128K64,
            Some("vector-2048") => Fc::Vector2048,
            None | Some("mma") => Fc::Mma,
            Some(other) => {
                bail!(
                    "{FC_ENV} must be window, r64t128, r64t128-k64, vector-2048 or mma (found {other:?})"
                )
            }
        };
        let kv = match value(kv, KV_ENV)? {
            Some("window") => Kv::Window,
            Some("c128-pair") => Kv::C128Pair,
            None | Some("mma") => Kv::Mma,
            Some(other) => bail!("{KV_ENV} must be window, c128-pair or mma (found {other:?})"),
        };
        Ok(Self { fc, kv })
    }

    pub(crate) fn fc_launch(self, tokens: usize) -> Result<Launch> {
        ensure!(
            (1..=2048).contains(&tokens),
            "Q8 FC prefill requires 1..=2048 rows"
        );
        let (entry, grid_x, tile) = match (self.fc, tokens) {
            (_, 1) => ("native_mtp_q8_sliced_k_fc_c4", 320, 5),
            (Fc::R64T128, 6..=2048) => (FC_WIDE, 80, 128),
            (Fc::R64T128K64, 6..=2048) => (FC_K64, 80, 128),
            (Fc::Vector2048, 2048) => (FC_VECTOR, 80, 128),
            (Fc::Mma, 49..=2048) => (FC_MMA, 80, 128),
            _ => ("native_mtp_q8_sliced_k_fc_c8", 320, 5),
        };
        Ok(Launch {
            entry,
            grid: [grid_x, u32::try_from(tokens.div_ceil(tile))?, 1],
        })
    }

    pub(crate) fn kv_launch(self, tokens: usize) -> Result<Option<Launch>> {
        ensure!(
            (1..=2048).contains(&tokens),
            "Q8 KV prefill requires 1..=2048 rows"
        );
        Ok(match (self.kv, tokens) {
            (Kv::Mma, 86..=2048) => Some(Launch {
                entry: KV_MMA,
                grid: [32, u32::try_from(tokens.div_ceil(128))?, 1],
            }),
            (Kv::C128Pair, 6..=2048) => Some(Launch {
                entry: KV_PAIR,
                grid: [64, u32::try_from(tokens.div_ceil(128))?, 1],
            }),
            _ => None,
        })
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn current() -> Result<Choices> {
    use std::sync::OnceLock;
    static VALUE: OnceLock<Result<Choices, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            Choices::parse(
                std::env::var_os(FC_ENV).as_deref(),
                std::env::var_os(KV_ENV).as_deref(),
            )
            .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests;
