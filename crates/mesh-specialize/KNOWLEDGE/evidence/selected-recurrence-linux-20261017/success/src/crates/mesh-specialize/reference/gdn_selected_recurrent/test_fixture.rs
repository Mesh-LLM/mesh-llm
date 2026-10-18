use super::{Input, Shape, WIDTH};

pub(super) struct Fixture {
    pub shape: Shape,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub qkv: Vec<u16>,
    pub beta: Vec<u16>,
    pub decay: Vec<f32>,
    pub initial: Vec<f32>,
}

impl Fixture {
    pub fn new(rows: usize, key_heads: usize, value_heads: usize) -> Self {
        Self {
            shape: Shape {
                rows,
                key_heads,
                value_heads,
                width: WIDTH,
            },
            q: vec![0.0; rows * key_heads * WIDTH],
            k: vec![0.0; rows * key_heads * WIDTH],
            qkv: vec![0; rows * (2 * key_heads + value_heads) * WIDTH],
            beta: vec![0; rows * value_heads],
            decay: vec![1.0; rows * value_heads],
            initial: vec![0.0; value_heads * WIDTH * WIDTH],
        }
    }

    pub fn input(&self) -> Input<'_> {
        Input {
            q: &self.q,
            k: &self.k,
            qkv: &self.qkv,
            beta: &self.beta,
            decay: &self.decay,
        }
    }

    pub fn value_index(&self, row: usize, head: usize) -> usize {
        (row * (2 * self.shape.key_heads + self.shape.value_heads)
            + 2 * self.shape.key_heads
            + head)
            * WIDTH
    }
}

pub(super) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

pub(super) fn number(value: usize) -> f32 {
    f32::from(u16::try_from(value).unwrap())
}

pub(super) fn bf(value: f32) -> u16 {
    super::arithmetic::bf16(value, at()).unwrap()
}

pub(super) fn at() -> super::arithmetic::At {
    super::arithmetic::At {
        row: 0,
        head: 0,
        column: 0,
        key: 0,
        lane: 0,
    }
}
