//! Host proof that the software E2M1 threshold encoder used by `quantize_group` equals
//! the PTX ISA definition of `cvt.rn.satfinite.e2m1x2.f32` on the packed epilogue's input
//! domain: finite magnitudes in `[0, 6]`. The ISA defines `.rn` as round to nearest,
//! ties to even mantissa, and `.satfinite` as clamping to the largest finite value (6).
//! The oracle below implements that definition independently (nearest grid level,
//! even code on ties); the device source is included unchanged. Hardware nibble order
//! and the instruction itself still need the GPU operator check.

#[path = "../../../../kernels/nvptx/nvfp4_quantize_ninfer/e2m1.rs"]
mod e2m1;

use e2m1::{encode_e2m1_magnitude, sign_byte};

const LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// PTX `.rn.satfinite` E2M1 code of a nonnegative finite value.
fn ptx_rn_satfinite(value: f32) -> u32 {
    let value = value.min(6.0);
    let mut best = 0;
    for (code, level) in LEVELS.iter().enumerate() {
        let (d, e) = ((value - level).abs(), (value - LEVELS[best]).abs());
        if d < e || (d == e && code % 2 == 0) {
            best = code;
        }
    }
    u32::try_from(best).unwrap()
}

fn next_up(v: f32) -> f32 {
    f32::from_bits(v.to_bits() + 1)
}

fn next_down(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        f32::from_bits(v.to_bits() - 1)
    }
}

/// Every level, every midpoint (each a tie), their f32 neighbours, the extremes of
/// the domain and the smallest subnormal and normal magnitudes.
fn boundary_table() -> Vec<f32> {
    let mut anchors: Vec<f32> = LEVELS.to_vec();
    anchors.extend(LEVELS.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    anchors.extend([f32::from_bits(1), f32::MIN_POSITIVE, 0.125, 5.999_999_5]);
    let mut table = Vec::new();
    for a in anchors {
        table.extend([
            next_down(next_down(a)),
            next_down(a),
            a,
            next_up(a),
            next_up(next_up(a)),
        ]);
    }
    table.retain(|v| (0.0..=6.0).contains(v));
    table
}

#[test]
fn midpoints_are_exact_ties() {
    for w in LEVELS.windows(2) {
        let mid = (w[0] + w[1]) / 2.0;
        assert_eq!(mid - w[0], w[1] - mid, "{mid}");
    }
}

#[test]
fn software_encoder_equals_ptx_rn_on_every_boundary() {
    let table = boundary_table();
    assert!(table.len() > 70);
    for v in table {
        assert_eq!(encode_e2m1_magnitude(v), ptx_rn_satfinite(v), "{v:e}");
    }
}

#[test]
fn ties_round_to_the_even_code() {
    for (mid, code) in [
        (0.25, 0),
        (0.75, 2),
        (1.25, 2),
        (1.75, 4),
        (2.5, 4),
        (3.5, 6),
        (5.0, 6),
    ] {
        assert_eq!(encode_e2m1_magnitude(mid), code, "{mid}");
        assert_eq!(ptx_rn_satfinite(mid), code, "{mid}");
    }
}

/// Dense sweep: every f32 in [0, 6] with the low 12 mantissa bits clear (about 260k
/// values), covering each binade uniformly in addition to the boundary table.
#[test]
fn software_encoder_equals_ptx_rn_on_a_dense_sweep() {
    let mut bits = 0_u32;
    while f32::from_bits(bits) <= 6.0 {
        let v = f32::from_bits(bits);
        assert_eq!(encode_e2m1_magnitude(v), ptx_rn_satfinite(v), "{v:e}");
        bits += 1 << 12;
    }
}

#[test]
fn sign_byte_places_each_input_sign_on_its_nibble() {
    assert_eq!(sign_byte(0x0000_0000), 0);
    assert_eq!(sign_byte(0x0000_8000), 0x08);
    assert_eq!(sign_byte(0x8000_0000), 0x80);
    assert_eq!(sign_byte(0x8000_8000), 0x88);
    assert_eq!(sign_byte(0x7fff_7fff), 0);
    for word in [0x8000_0001_u32, 0x3f80_bf80, 0xbf80_3f80] {
        let low = ((word & 0xffff) >> 12) & 0x8;
        let high = ((word >> 16) >> 12) & 0x8;
        assert_eq!(sign_byte(word), low | (high << 4), "{word:#x}");
    }
}
