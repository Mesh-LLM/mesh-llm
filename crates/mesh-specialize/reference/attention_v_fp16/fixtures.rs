//! Literal expectations established independently of the conversion oracle.

use super::cache::{AppendShape, CacheImage};
use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub struct ConversionCase {
    pub label: &'static str,
    pub bf16: u16,
    pub fp16: u16,
}

pub const CONVERSIONS: &[ConversionCase] = &[
    ConversionCase {
        label: "positive zero",
        bf16: 0x0000,
        fp16: 0x0000,
    },
    ConversionCase {
        label: "negative zero",
        bf16: 0x8000,
        fp16: 0x8000,
    },
    ConversionCase {
        label: "BF16 minimum subnormal",
        bf16: 0x0001,
        fp16: 0x0000,
    },
    ConversionCase {
        label: "negative BF16 subnormal",
        bf16: 0x8001,
        fp16: 0x8000,
    },
    ConversionCase {
        label: "BF16 minimum normal",
        bf16: 0x0080,
        fp16: 0x0000,
    },
    ConversionCase {
        label: "below half minimum subnormal",
        bf16: 0x32ff,
        fp16: 0x0000,
    },
    ConversionCase {
        label: "zero even tie",
        bf16: 0x3300,
        fp16: 0x0000,
    },
    ConversionCase {
        label: "negative zero even tie",
        bf16: 0xb300,
        fp16: 0x8000,
    },
    ConversionCase {
        label: "above zero tie",
        bf16: 0x3301,
        fp16: 0x0001,
    },
    ConversionCase {
        label: "negative above zero tie",
        bf16: 0xb301,
        fp16: 0x8001,
    },
    ConversionCase {
        label: "FP16 minimum subnormal",
        bf16: 0x3380,
        fp16: 0x0001,
    },
    ConversionCase {
        label: "odd lower tie rounds up",
        bf16: 0x33c0,
        fp16: 0x0002,
    },
    ConversionCase {
        label: "even lower tie rounds down",
        bf16: 0x3420,
        fp16: 0x0002,
    },
    ConversionCase {
        label: "second odd lower tie",
        bf16: 0x3460,
        fp16: 0x0004,
    },
    ConversionCase {
        label: "negative odd lower tie",
        bf16: 0xb3c0,
        fp16: 0x8002,
    },
    ConversionCase {
        label: "negative even lower tie",
        bf16: 0xb420,
        fp16: 0x8002,
    },
    ConversionCase {
        label: "last BF16 below half normal",
        bf16: 0x387f,
        fp16: 0x03fc,
    },
    ConversionCase {
        label: "FP16 minimum normal",
        bf16: 0x3880,
        fp16: 0x0400,
    },
    ConversionCase {
        label: "one",
        bf16: 0x3f80,
        fp16: 0x3c00,
    },
    ConversionCase {
        label: "normal mantissa",
        bf16: 0x3f81,
        fp16: 0x3c08,
    },
    ConversionCase {
        label: "negative one and a half",
        bf16: 0xbfc0,
        fp16: 0xbe00,
    },
    ConversionCase {
        label: "largest BF16 within half range",
        bf16: 0x477f,
        fp16: 0x7bf8,
    },
    ConversionCase {
        label: "first BF16 above half range",
        bf16: 0x4780,
        fp16: 0x7c00,
    },
    ConversionCase {
        label: "negative overflow",
        bf16: 0xc780,
        fp16: 0xfc00,
    },
    ConversionCase {
        label: "BF16 maximum",
        bf16: 0x7f7f,
        fp16: 0x7c00,
    },
    ConversionCase {
        label: "positive infinity",
        bf16: 0x7f80,
        fp16: 0x7c00,
    },
    ConversionCase {
        label: "negative infinity",
        bf16: 0xff80,
        fp16: 0xfc00,
    },
];

pub const APPEND_SHAPES: &[AppendShape] = &[
    AppendShape {
        rows: 1,
        kv_heads: 1,
        width: 3,
        past: 0,
        capacity: 2,
    },
    AppendShape {
        rows: 2,
        kv_heads: 3,
        width: 255,
        past: 1,
        capacity: 4,
    },
    AppendShape {
        rows: 5,
        kv_heads: 4,
        width: 256,
        past: 63,
        capacity: 69,
    },
    AppendShape {
        rows: 8,
        kv_heads: 4,
        width: 256,
        past: 65,
        capacity: 74,
    },
    AppendShape {
        rows: 9,
        kv_heads: 4,
        width: 256,
        past: 7,
        capacity: 17,
    },
    AppendShape {
        rows: 63,
        kv_heads: 4,
        width: 256,
        past: 1,
        capacity: 65,
    },
    AppendShape {
        rows: 64,
        kv_heads: 4,
        width: 256,
        past: 63,
        capacity: 128,
    },
    AppendShape {
        rows: 65,
        kv_heads: 4,
        width: 256,
        past: 64,
        capacity: 130,
    },
    AppendShape {
        rows: 129,
        kv_heads: 1,
        width: 2,
        past: 127,
        capacity: 257,
    },
    AppendShape {
        rows: 2047,
        kv_heads: 1,
        width: 3,
        past: 1,
        capacity: 2049,
    },
    AppendShape {
        rows: 2048,
        kv_heads: 4,
        width: 256,
        past: 32_767,
        capacity: 40_960,
    },
];

pub struct AppendFixture {
    pub shape: AppendShape,
    pub keys: Vec<u16>,
    pub values: Vec<u16>,
    pub initial: CacheImage,
    pub expected: CacheImage,
}

/// Includes prefix/suffix sentinels, odd-width launch tails, and distinct K/V words.
/// Expected V words come from the literal table, never from `bf16_to_fp16`.
pub fn append_fixture(shape: AppendShape) -> Result<AppendFixture> {
    let (incoming, start, total) = shape.extents()?;
    let keys = (0..incoming)
        .map(|index| CONVERSIONS[(index + 7) % CONVERSIONS.len()].bf16)
        .collect::<Vec<_>>();
    let values = (0..incoming)
        .map(|index| CONVERSIONS[index % CONVERSIONS.len()].bf16)
        .collect();
    let initial = CacheImage {
        keys_bf16: vec![0x7fa5; total],
        values_fp16: vec![0x7d55; total],
    };
    let mut expected = initial.clone();
    for index in 0..incoming {
        expected.keys_bf16[start + index] = keys[index];
        expected.values_fp16[start + index] = CONVERSIONS[index % CONVERSIONS.len()].fp16;
    }
    Ok(AppendFixture {
        shape,
        keys,
        values,
        initial,
        expected,
    })
}
