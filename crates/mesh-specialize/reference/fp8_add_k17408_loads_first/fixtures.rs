use super::{Inputs, K};

pub struct Fixture {
    pub name: String,
    pub input: Vec<u16>,
    pub weight: Vec<u8>,
    pub scale: Vec<u16>,
    pub residual: Vec<u16>,
}

impl Fixture {
    pub fn inputs(&self) -> Inputs<'_> {
        Inputs {
            input: &self.input,
            weight: &self.weight,
            scale: &self.scale,
            residual: &self.residual,
        }
    }
}

pub fn signed_tail(n: usize) -> Fixture {
    let mut input = vec![0; K];
    input[K - 1] = 0x4000;
    let mut weight = vec![0; n * K];
    for (index, row) in weight.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        row[K - 1] = if index % 2 == 0 { 0x38 } else { 0xb8 };
    }
    Fixture {
        name: format!("signed-final-phase-n{n}"),
        input,
        weight,
        scale: (0..n)
            .map(|row| [0x3f80, 0xbf00, 0, 0x8000][row % 4])
            .collect(),
        residual: vec![0x3f00; n],
    }
}

pub fn cancellation() -> Fixture {
    let mut fixture = signed_tail(1);
    fixture.name = "same-chain-four-phase-cancellation".into();
    fixture.input.fill(0);
    fixture.weight.fill(0);
    for (column, bits) in [(0, 0x4b80), (256, 0x3f80), (512, 0xcb80), (768, 0x3f80)] {
        fixture.input[column] = bits;
        fixture.weight[column] = 0x38;
    }
    fixture.residual.fill(0);
    fixture
}

pub fn residual_rounding() -> Fixture {
    let mut input = vec![0; K];
    input[0] = 0x3f80;
    input[1] = 0x4080;
    input[2] = 0x4000;
    let mut weight = vec![0; 3 * K];
    for row in weight.as_chunks_mut::<K>().0 {
        row[0] = 0x38;
        row[1] = 0x01;
    }
    weight[K + 1] = 0x03;
    weight[2 * K + 1] = 0;
    weight[2 * K + 2] = 0x01;
    Fixture {
        name: "residual-ties-and-premature-projection-rounding".into(),
        input,
        weight,
        scale: vec![0x3f80; 3],
        residual: vec![0x3f80, 0x3f80, 0xbf80],
    }
}

pub fn patterned(n: usize) -> Fixture {
    const INPUTS: [u16; 8] = [0x3f80, 0xbf80, 0x4000, 0x3b80, 0x4380, 0xc380, 0, 0x8000];
    const CODES: [u8; 8] = [0x38, 0xb8, 0x01, 0x81, 0x7e, 0xfe, 0, 0x80];
    Fixture {
        name: format!("mixed-n{n}"),
        input: (0..K)
            .map(|column| INPUTS[(column * 3 + column / 256) % 8])
            .collect(),
        weight: (0..n * K)
            .map(|column| CODES[(column * 5 + column / K) % 8])
            .collect(),
        scale: (0..n)
            .map(|row| [0x3f80, 0xbf00, 0x3b80, 0xbb80][row % 4])
            .collect(),
        residual: (0..n)
            .map(|row| [0x3f80, 0xbf80, 0, 0x8000][row % 4])
            .collect(),
    }
}
