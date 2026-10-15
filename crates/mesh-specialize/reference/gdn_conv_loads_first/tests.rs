use super::arithmetic::{bf16, decode, projection};
use super::{Inputs, Matrix, run};

struct Fixture {
    input: Vec<u16>,
    qkv: Vec<u8>,
    scales: Vec<u16>,
    z: Vec<u8>,
    z_scales: Vec<u16>,
    taps: Vec<u16>,
    history: Vec<u16>,
}

impl Fixture {
    fn new(n: usize, z_rows: usize, k: usize) -> Self {
        Self {
            input: vec![bf16(1.0); k],
            qkv: vec![0; n * k],
            scales: vec![bf16(1.0); n],
            z: vec![0; z_rows * k],
            z_scales: vec![bf16(1.0); z_rows],
            taps: vec![0; 4 * n],
            history: vec![0; 3 * n],
        }
    }

    fn inputs(&self) -> Inputs<'_> {
        Inputs {
            input: &self.input,
            qkv: Matrix {
                codes: &self.qkv,
                scales: &self.scales,
            },
            z: Matrix {
                codes: &self.z,
                scales: &self.z_scales,
            },
            taps: &self.taps,
            history: &self.history,
        }
    }
}

#[test]
fn history_retains_raw_projection_when_convolution_uses_unrounded_value() {
    // Given: projection 1 + 1/256 lies exactly on an even BF16 boundary.
    let mut fixture = Fixture::new(2, 1, 256);
    fixture.qkv[0] = 0x38;
    fixture.qkv[1] = 0x02;
    fixture.history = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0].map(bf16).to_vec();
    fixture.taps = [2.0, 2.0, -1.0, -1.0, 0.5, 0.5, 1.0, 1.0]
        .map(bf16)
        .to_vec();
    // When
    let output = run(&fixture.inputs()).unwrap();
    // Then
    assert_eq!(
        output.projected[0].to_bits(),
        (1.0_f32 + 1.0 / 256.0).to_bits()
    );
    assert_eq!(
        output.convolution[0].to_bits(),
        (2.5_f32 + 1.0 / 256.0).to_bits()
    );
    assert_eq!(
        output.history,
        [bf16(2.0), bf16(-2.0), bf16(3.0), bf16(-3.0), bf16(1.0), 0]
    );
}

#[test]
fn signed_scales_preserve_negative_zero_in_history_and_plain_z() {
    // Given
    let mut fixture = Fixture::new(2, 3, 256);
    fixture.qkv[0] = 0x38;
    fixture.qkv[256] = 0x38;
    fixture.scales = vec![0x8000, bf16(-0.5)];
    fixture.z[0] = 0x38;
    fixture.z[256] = 0x38;
    fixture.z[512] = 0x38;
    fixture.z_scales = vec![0x8000, bf16(-0.5), bf16(2.0)];
    // When
    let output = run(&fixture.inputs()).unwrap();
    // Then
    assert_eq!(&output.history[4..], &[0x8000, bf16(-0.5)]);
    assert_eq!(output.z, [0x8000, bf16(-0.5), bf16(2.0)]);
}

#[test]
fn four_chains_keep_baseline_cancellation_when_serial_dot_would_differ() {
    // Given: chain 0 loses the unit term before cancellation, unlike FP64 dot.
    let mut input = vec![0; 768];
    let mut codes = vec![0; 768];
    input[0] = bf16(16_777_216.0);
    input[256] = bf16(1.0);
    input[512] = bf16(-16_777_216.0);
    codes[0] = 0x38;
    codes[256] = 0x38;
    codes[512] = 0x38;
    // When
    let total = projection(&input, &codes);
    // Then
    assert_eq!(total.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn convolution_keeps_oldest_first_fma_order_when_terms_cancel() {
    // Given
    let mut fixture = Fixture::new(2, 1, 256);
    fixture.history = [16_777_216.0, 0.0, 1.0, 0.0, -16_777_216.0, 0.0]
        .map(bf16)
        .to_vec();
    fixture.taps = vec![bf16(1.0); 8];
    // When
    let output = run(&fixture.inputs()).unwrap();
    // Then
    assert_eq!(output.convolution[0].to_bits(), 0.0_f32.to_bits());
}

#[test]
fn matrix_boundary_and_odd_z_tail_remain_independent_across_ctas() {
    // Given: QKV ends inside a CTA and Z ends in an odd two-row warp.
    for (n, z_rows, k) in [(2, 1, 256), (14, 3, 512), (18, 17, 768), (30, 5, 1280)] {
        let mut fixture = Fixture::new(n, z_rows, k);
        for row in 0..n {
            fixture.qkv[row * k] = 0x38;
        }
        for row in 0..z_rows {
            fixture.z[row * k + k - 1] = 0x40;
        }
        fixture.taps[3 * n..].fill(bf16(1.0));
        // When
        let output = run(&fixture.inputs()).unwrap();
        // Then: each segment's final row has its own projection and history extent.
        assert_eq!(
            output
                .projected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![1.0_f32.to_bits(); n]
        );
        assert_eq!(output.z, vec![bf16(2.0); z_rows]);
        assert_eq!(&output.history[2 * n..], vec![bf16(1.0); n]);
        assert_eq!(output.qkv.len(), n);
    }
}

#[test]
fn rejects_nonfinite_weights_at_reference_boundary() {
    // Given
    let mut fixture = Fixture::new(2, 1, 256);
    fixture.qkv[0] = 0x7f;
    // When
    let result = run(&fixture.inputs());
    // Then
    assert!(result.is_err());
}

#[test]
fn rejects_odd_qkv_boundary_when_two_row_warp_would_straddle_matrices() {
    // Given
    let fixture = Fixture::new(3, 1, 256);
    // When
    let result = run(&fixture.inputs());
    // Then
    assert!(result.is_err());
}

#[test]
fn rejects_partial_k_phase_when_vector_loads_would_exceed_input() {
    // Given
    let fixture = Fixture::new(2, 1, 257);
    // When
    let result = run(&fixture.inputs());
    // Then
    assert!(result.is_err());
}

#[test]
fn history_rounding_is_even_when_projection_is_a_bf16_tie() {
    // Given
    let value = f32::from_bits(0x3f81_8000);
    // When
    let bits = bf16(value);
    // Then
    assert_eq!(bits, 0x3f82);
    assert_eq!(decode(bits).to_bits(), 0x3f82_0000);
}
