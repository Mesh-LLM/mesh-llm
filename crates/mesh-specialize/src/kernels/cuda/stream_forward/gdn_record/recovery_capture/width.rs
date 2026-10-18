use anyhow::{Result, bail};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Width {
    #[default]
    Two,
    Five,
}

impl Width {
    pub(crate) fn from_rows(rows: usize) -> Result<Self> {
        match rows {
            2 => Ok(Self::Two),
            5 => Ok(Self::Five),
            _ => bail!("recovery physical width must be 2 or 5"),
        }
    }

    pub(crate) const fn rows(self) -> usize {
        match self {
            Self::Two => 2,
            Self::Five => 5,
        }
    }

    pub(crate) const fn capacity(self) -> usize {
        106 + self.rows()
    }

    pub(crate) const fn required(self) -> usize {
        self.rows() * super::LAYERS * 2
    }

    pub(crate) const fn sizes(self) -> &'static [usize] {
        match self {
            Self::Two => &super::SIZES,
            Self::Five => &[
                super::STATE,
                super::HISTORY,
                40960,
                40960,
                102400,
                480,
                960,
                super::HISTORY,
                61440,
                122880,
                102400,
            ],
        }
    }

    pub(crate) const fn words(self) -> &'static [usize] {
        match self {
            Self::Two => &super::WORDS,
            Self::Five => &[4, 2, 4, 4, 2, 2, 4, 2, 2, 4, 2],
        }
    }

    pub(crate) const fn names(self) -> &'static [&'static str] {
        match self {
            Self::Two => &super::NAMES,
            Self::Five => &[
                "S0",
                "H0",
                "Q",
                "K",
                "full_conv",
                "beta",
                "decay",
                "prepared_history",
                "readout_bf16",
                "readout_fp32",
                "projected_qkv",
            ],
        }
    }

    pub(crate) const fn phases(self) -> &'static [super::Phase] {
        use super::Phase::{Inputs, Pre, Projected, Readout};
        match self {
            Self::Two => &[Pre, Inputs, Readout],
            Self::Five => &[Pre, Projected, Inputs, Readout],
        }
    }

    pub(crate) const fn poison_bytes(self) -> usize {
        self.rows() * 24576
    }

    pub(crate) const fn record_sizes(self) -> [usize; 6] {
        [
            super::STATE,
            super::HISTORY,
            self.rows() * 8192,
            self.rows() * 192,
            self.poison_bytes(),
            self.rows() * 20480,
        ]
    }
}
