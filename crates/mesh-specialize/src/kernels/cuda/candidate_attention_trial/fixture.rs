use super::{CAPACITY, Candidate};
use crate::{attention_online_reference::Attention, attention_split_fp8_v2_reference as fp8,
    attention_v2_reference as bf16, entry_reference::round_bf16};
use anyhow::Result;

#[derive(Clone, Copy)]
pub(super) struct Spec {
    pub candidate: Candidate,
    pub rows: usize,
    pub uniform: bool,
}

pub(super) struct Fixture {
    pub spec: Spec,
    pub past: usize,
    pub q: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub codes_k: Vec<u8>,
    pub codes_v: Vec<u8>,
    pub ks: Vec<u16>,
    pub vs: Vec<u16>,
}

fn hash(index: usize, seed: u32) -> Result<u32> {
    let mut hash = u32::try_from(index)?.wrapping_add(seed);
    hash = (hash ^ (hash >> 16)).wrapping_mul(0x7feb_352d);
    hash = (hash ^ (hash >> 15)).wrapping_mul(0x846c_a68b);
    Ok(hash ^ (hash >> 16))
}

fn signed(index: usize, seed: u32) -> Result<f32> {
    let value = i16::try_from(hash(index, seed)? % 1025)? - 512;
    Ok(f32::from(value) / 512.0)
}

impl Fixture {
    pub(super) fn new(spec: Spec, past: usize) -> Result<Self> {
        let mut fixture = Self { spec, past, q: vec![0; spec.rows * 24 * 256],
            k: Vec::new(), v: Vec::new(), codes_k: Vec::new(), codes_v: Vec::new(),
            ks: Vec::new(), vs: Vec::new() };
        if !spec.uniform {
            for (index, value) in fixture.q.iter_mut().enumerate() {
                *value = round_bf16(signed(index, 17)? * 0.25);
            }
        }
        match spec.candidate {
            Candidate::M1 => fixture.bf16()?,
            Candidate::Fp8 => fixture.compressed()?,
        }
        Ok(fixture)
    }

    fn bf16(&mut self) -> Result<()> {
        self.k = vec![0x7fc1; CAPACITY * 4 * 256];
        self.v = self.k.clone();
        for index in 0..(self.past + self.spec.rows) * 4 * 256 {
            self.k[index] = round_bf16(signed(index, 311)? * 0.25);
            self.v[index] = round_bf16(signed(index, 971)?);
        }
        Ok(())
    }

    fn compressed(&mut self) -> Result<()> {
        self.codes_k = vec![0x7f; CAPACITY * 4 * 256];
        self.codes_v = vec![0xff; CAPACITY * 4 * 256];
        self.ks = vec![0x7c00; CAPACITY * 4];
        self.vs = vec![0; CAPACITY * 4];
        let scales = [1, 0x03ff, 0x0400, 0x3000, 0x3800, 0x3c00];
        let codes = [0, 0x80, 1, 0x81, 7, 0x87, 0x30, 0xb0, 0x38, 0xb8, 0x40, 0xc0];
        for row in 0..(self.past + self.spec.rows) * 4 {
            self.ks[row] = scales[row % scales.len()];
            self.vs[row] = scales[(row + 3) % scales.len()];
            for channel in 0..256 {
                let index = row * 256 + channel;
                let kh = usize::try_from(hash(index, 311)? % 12)?;
                let vh = usize::try_from(hash(index, 971)? % 12)?;
                self.codes_k[index] = codes[kh];
                self.codes_v[index] = codes[vh];
            }
        }
        Ok(())
    }

    pub(super) fn shape(&self) -> fp8::Shape {
        fp8::Shape { rows: self.spec.rows, past: self.past, capacity: CAPACITY, scale: 0.0625 }
    }

    pub(super) fn expected(&self) -> Result<Attention> {
        match self.spec.candidate {
            Candidate::M1 => bf16::run(&self.q, &self.k, &self.v, 1, self.past, CAPACITY),
            Candidate::Fp8 => fp8::run(fp8::Inputs { q: &self.q, k: &self.codes_k,
                v: &self.codes_v, k_scale: &self.ks, v_scale: &self.vs }, self.shape()),
        }
    }

    pub(super) fn input_bytes(&self) -> Vec<Vec<u8>> {
        let mut planes = vec![words(&self.q)];
        match self.spec.candidate {
            Candidate::M1 => planes.extend([words(&self.k), words(&self.v)]),
            Candidate::Fp8 => planes.extend([self.codes_k.clone(), self.codes_v.clone(),
                words(&self.ks), words(&self.vs)]),
        }
        planes
    }
}

pub(super) fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}
