use super::{Inputs, Shape};

pub const TAIL_ROWS: [usize; 9] = [127, 128, 129, 255, 256, 257, 511, 512, 513];

pub struct Fixture {
    pub shape: Shape,
    pub a: Vec<u8>,
    pub w: Vec<u8>,
    pub sa: Vec<u8>,
    pub sw: Vec<u8>,
    pub residual: Vec<u16>,
}

impl Fixture {
    pub fn inputs(&self) -> Inputs<'_> {
        Inputs {
            shape: self.shape,
            factor: 0.25,
            a: &self.a,
            w: &self.w,
            sa: &self.sa,
            sw: &self.sw,
            residual: &self.residual,
        }
    }
}

/// Scatter by native tile traversal, independently of the consumer offset formula.
pub fn native_scales(shape: Shape, logical: &[u8]) -> Vec<u8> {
    let groups = shape.k / 16;
    let mut native = Vec::with_capacity(shape.n * groups);
    for block in 0..shape.n / 128 {
        for quartet in 0..groups / 4 {
            for row_low in 0..32 {
                for row_high in 0..4 {
                    for group_low in 0..4 {
                        let row = block * 128 + row_high * 32 + row_low;
                        native.push(logical[row * groups + quartet * 4 + group_low]);
                    }
                }
            }
        }
    }
    native
}

/// Two nonzero G16 groups, including the final group, with signed codes/scales.
pub fn sparse(m: usize, n: usize, k: usize) -> Fixture {
    let shape = Shape { m, n, k };
    let groups = k / 16;
    let mut a = vec![0; m * k / 2];
    let mut w = vec![0; n * k / 2];
    let mut sa = vec![0x38; m * groups];
    let mut sw = vec![0x38; n * groups];
    for row in 0..m {
        a[row * k / 2] = 0x21;
        a[(row + 1) * k / 2 - 8] = 0xfa;
        sa[row * groups] = 0x40;
        sa[(row + 1) * groups - 1] = 0xb8;
    }
    for row in 0..n {
        w[row * k / 2] = 0x12;
        w[(row + 1) * k / 2 - 8] = 0x12;
        sw[row * groups] = if row < 128 { 0xb0 } else { 0x38 };
        sw[(row + 1) * groups - 1] = if row < 128 { 0xc0 } else { 0x48 };
    }
    Fixture {
        shape,
        a,
        w,
        sa,
        sw: native_scales(shape, &sw),
        residual: vec![0xbf00; m * n],
    }
}
