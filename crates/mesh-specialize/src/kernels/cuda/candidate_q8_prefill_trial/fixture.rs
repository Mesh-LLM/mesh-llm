use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub(super) enum Shape { Fc, Kv }

impl Shape {
    pub(super) const fn entry(self) -> &'static str {
        match self {
            Self::Fc => "native_mtp_q8_fc_r64t128",
            Self::Kv => "native_mtp_q8_kv_c128_pair",
        }
    }
    pub(super) const fn width(self) -> usize { match self { Self::Fc => 10240, Self::Kv => 5120 } }
    pub(super) const fn parents(self) -> usize { match self { Self::Fc => 5120, Self::Kv => 14336 } }
    pub(super) const fn rows(self) -> usize { match self { Self::Fc => 5120, Self::Kv => 1024 } }
    pub(super) const fn first(self) -> &'static [usize] {
        match self { Self::Fc => &[0], Self::Kv => &[6144, 13312] }
    }
    pub(super) const fn grid_x(self) -> u32 { match self { Self::Fc => 80, Self::Kv => 64 } }
    pub(super) const fn shared(self) -> i32 { match self { Self::Fc => 10496, Self::Kv => 18432 } }
}

#[derive(Clone, Copy)]
pub(super) enum Kind { Boundaries, Ties }

impl Kind {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Boundaries => "signed-g32-boundaries-cancellation-parent-decoys",
            Self::Ties => "positive-negative-even-odd-bf16-rne-ties",
        }
    }
}

pub(super) struct Term {
    pub(super) column: usize,
    pub(super) code: i8,
    pub(super) scale_units: i16,
}

pub(super) struct Fixture {
    pub(super) shape: Shape,
    pub(super) kind: Kind,
    pub(super) codes: Vec<u8>,
    pub(super) scales: Vec<u16>,
}

impl Fixture {
    pub(super) fn new(shape: Shape, kind: Kind) -> Result<Self> {
        let width = shape.width();
        let groups = width / 32;
        let mut codes = vec![0x7f; shape.parents() * width];
        let mut scales: Vec<_> = (0..shape.parents() * groups)
            .map(|index| if index.is_multiple_of(2) { 0 } else { 0x8000 }).collect();
        for row in 0..shape.parents() {
            let terms = terms(shape, kind, row)?;
            for term in &terms {
                codes[row * width + term.column / 32 * 32..row * width + term.column / 32 * 32 + 32].fill(0);
                scales[row * groups + term.column / 32] = scale_bits(term.scale_units)?;
            }
            for term in terms { codes[row * width + term.column] = term.code.to_ne_bytes()[0]; }
        }
        Ok(Self { shape, kind, codes, scales })
    }

    pub(super) fn input(&self, tokens: usize) -> Result<Vec<u16>> {
        ensure!((1..=2048).contains(&tokens), "trial token extent invalid");
        Ok((0..tokens * self.shape.width()).map(|index| {
            activation(self.kind, index / self.shape.width(), index % self.shape.width())
        }).collect())
    }

    pub(super) fn admit(&self, input: &[u16]) -> Result<()> {
        let width = self.shape.width();
        ensure!(self.codes.len() == self.shape.parents() * width, "full code parent required");
        ensure!(self.scales.len() == self.shape.parents() * (width / 32), "full scale parent required");
        ensure!(self.scales.iter().all(|word| word & 0x7c00 != 0x7c00), "finite scales required");
        ensure!(input.len().is_multiple_of(width) && (1..=2048).contains(&(input.len() / width)), "input extent invalid");
        ensure!(input.iter().all(|word| matches!(word, 0 | 0x8000 | 0x3f00 | 0xbf00 | 0x3f80 | 0xbf80 | 0x4000 | 0xc000)), "input outside exact domain");
        Ok(())
    }
}

pub(super) fn activation(kind: Kind, token: usize, column: usize) -> u16 {
    let shift = match kind { Kind::Boundaries => column % 8, Kind::Ties => 0 };
    [0, 0x8000, 0x3f00, 0xbf00, 0x3f80, 0xbf80, 0x4000, 0xc000][(token + shift) % 8]
}

pub(super) fn terms(shape: Shape, kind: Kind, row: usize) -> Result<Vec<Term>> {
    let term = |column, code, scale_units| Term { column, code, scale_units };
    let signature = i8::try_from(row % 61 + 1)?;
    Ok(match kind {
        Kind::Boundaries => vec![
            term(31, -128, -256), term(32, 127, 128), term(63, -1, 128),
            term(64, signature, 256), term(96, signature, -256),
            term((4 + row % (shape.width() / 32 - 5)) * 32 + row % 16, signature, 512),
            term(shape.width() - 1, -signature, 1),
        ],
        Kind::Ties => vec![term(0, 1, 256), term(32, if row.is_multiple_of(2) { 1 } else { 3 }, 1)],
    })
}

fn scale_bits(units: i16) -> Result<u16> {
    Ok(match units {
        -256 => 0xbc00, 128 => 0x3800, 256 => 0x3c00, 512 => 0x4000, 1 => 0x1c00,
        _ => anyhow::bail!("fixture scale is not a declared power of two"),
    })
}
