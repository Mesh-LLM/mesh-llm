//! Shared-weight FP8 projection; selected only by `MESH_SPECIALIZE_VERIFY_SHARED_FP8=on`.
#[cfg(any(target_os = "linux", test))]
use super::canonical_fp8_rows::reference as oracle;
use anyhow::{Result, ensure};

pub const KERNELS: [&str; 5] = [
    "fp8_a16_shared_t1",
    "fp8_a16_shared_t2",
    "fp8_a16_shared_t3",
    "fp8_a16_shared_t4",
    "fp8_a16_shared_t5",
];
pub const THREADS: u32 = 256;

/// Resolve an explicit specialization. Never redirects an unsupported shape.
pub fn geometry(n: usize, k: usize, tokens: usize) -> Result<[u32; 3]> {
    super::canonical_fp8_rows::geometry(n, k, tokens)?;
    // Bound every dense plane's byte count before allocation or pointer arithmetic.
    for (a, b, bytes) in [(n, k, 1), (tokens, k, 2), (tokens, n, 4)] {
        ensure!(
            a.checked_mul(b)
                .and_then(|v| v.checked_mul(bytes))
                .is_some_and(|v| v <= isize::MAX as usize),
            "dense plane byte count exceeds addressable allocation"
        );
    }
    Ok([u32::try_from(n)?.div_ceil(16), 1, 1])
}

/// Explicit standalone diagnostic entry. Parent owns module and CLI registration.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_shared_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("canonical FP8 shared check requires Linux CUDA");
    }
}

/// Zero-tolerance M1 vs token-row vs both shared builds over every model width.
pub fn check_verify_shared(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::canonical_fp8_shared_trial::run_three_way(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("verify shared FP8 exact check requires Linux CUDA");
    }
}

/// Exact all-channel comparison plus the existing independent bounded FP64 oracle.
/// `previous` is the original candidate before reversing token order.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn compare(
    f: &oracle::Fixture,
    control: (&[u16], &[f32]),
    actual: (&[u16], &[f32]),
    previous: Option<(&[u16], &[f32])>,
) -> Result<serde_json::Value> {
    let count = f.tokens * f.n;
    ensure!(
        [
            control.0.len(),
            control.1.len(),
            actual.0.len(),
            actual.1.len()
        ]
        .into_iter()
        .all(|len| len == count),
        "comparison plane length mismatch"
    );
    if let Some(p) = previous {
        ensure!(
            p.0.len() == count && p.1.len() == count,
            "previous plane length mismatch"
        );
    }
    let raw_mismatches = (0..count)
        .filter(|&i| actual.1[i].to_bits() != control.1[i].to_bits())
        .count();
    let bf16_mismatches = (0..count).filter(|&i| actual.0[i] != control.0[i]).count();
    let finite = (0..count).all(|i| {
        actual.1[i].is_finite()
            && control.1[i].is_finite()
            && oracle::bf16(actual.0[i]).is_finite()
            && oracle::bf16(control.0[i]).is_finite()
    });
    let rne = (0..count).all(|i| {
        actual.0[i] == oracle::round_bf16(actual.1[i])
            && control.0[i] == oracle::round_bf16(control.1[i])
    });
    let permutation = previous.is_none_or(|p| {
        (0..count).all(|i| {
            let old = (f.tokens - 1 - i / f.n) * f.n + i % f.n;
            actual.0[i] == p.0[old] && actual.1[i].to_bits() == p.1[old].to_bits()
        })
    });
    let channels = f.sampled_channels();
    let relative = oracle::relative_bound(f.k)?;
    let mut failures = 0;
    let mut worst_ratio = 0.0_f64;
    for t in 0..f.tokens {
        for &c in &channels {
            let dot = f.dot(t, c)?;
            let bound = relative * dot.absolute;
            for value in [control.1[t * f.n + c], actual.1[t * f.n + c]] {
                let error = (f64::from(value) - dot.value).abs();
                failures += usize::from(!error.is_finite() || error > bound);
                worst_ratio = worst_ratio.max(if error == 0.0 { 0.0 } else { error / bound });
            }
        }
    }
    Ok(serde_json::json!({
        "compared_values":count, "raw_bit_mismatches":raw_mismatches,
        "bf16_bit_mismatches":bf16_mismatches, "finite":finite, "bf16_rne":rne,
        "permutation_and_unused_suffix_invariant":permutation,
        "oracle_channels":channels, "oracle_values_checked":channels.len()*f.tokens*2,
        "oracle_over_bound":failures, "relative_bound":relative,
        "worst_error_over_bound":worst_ratio,
        "passed":raw_mismatches==0 && bf16_mismatches==0 && finite && rne && permutation && failures==0
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_when_shared_tokens_have_channel_tail() {
        // Given five tokens and a partial second channel CTA.
        let shape = (17, 5120, 5);
        // When resolving the shared-weight grid.
        let grid = geometry(shape.0, shape.1, shape.2).unwrap();
        // Then token planes share the channel CTA rather than adding Y CTAs.
        assert_eq!(grid, [2, 1, 1]);
    }

    #[test]
    fn geometry_when_dimensions_or_allocation_are_invalid() {
        // Given unsupported dense matrix contracts.
        let bad = [
            (0, 256, 1),
            (1, 0, 1),
            (1, 257, 1),
            (1, 256, 0),
            (1, 256, 6),
            (usize::MAX, 256, 1),
            (u32::MAX as usize, u32::MAX as usize - 255, 5),
        ];
        // When resolving each shape, then none silently falls back or wraps.
        assert!(bad.into_iter().all(|(n, k, t)| geometry(n, k, t).is_err()));
    }

    fn fixture() -> (oracle::Fixture, Vec<u16>, Vec<f32>) {
        let f = oracle::Fixture::new(2, 256, 2, oracle::Pattern::Bf16Boundary);
        let raw = (0..4)
            .map(|i| f.dot(i / 2, i % 2).unwrap().value as f32)
            .collect::<Vec<_>>();
        let rounded = raw.iter().copied().map(oracle::round_bf16).collect();
        (f, rounded, raw)
    }

    #[test]
    fn comparison_when_raw_changes_below_bf16_resolution() {
        // Given exact boundary dots with one raw bit corrupted.
        let (f, rounded, raw) = fixture();
        let mut changed = raw.clone();
        changed[0] = f32::from_bits(raw[0].to_bits() + 1);
        // When comparing every value against ordinary and FP64.
        let result = compare(&f, (&rounded, &raw), (&rounded, &changed), None).unwrap();
        // Then oracle tolerance cannot waive the raw mismatch.
        assert_eq!(result["oracle_over_bound"], 0);
        assert_eq!(result["raw_bit_mismatches"], 1);
        assert_eq!(result["passed"], false);
    }

    #[test]
    fn comparison_when_bf16_only_is_corrupted() {
        // Given identical raw planes and one rounded bit corrupted.
        let (f, rounded, raw) = fixture();
        let mut changed = rounded.clone();
        changed[3] ^= 1;
        // When comparing the planes, then BF16 independently fails.
        let result = compare(&f, (&rounded, &raw), (&changed, &raw), None).unwrap();
        assert_eq!(result["raw_bit_mismatches"], 0);
        assert_eq!(result["bf16_bit_mismatches"], 1);
        assert_eq!(result["passed"], false);
    }

    #[test]
    fn comparison_when_control_matches_but_token_permutation_is_wrong() {
        // Given a repeated result instead of reversing two distinct token planes.
        let (f, rounded, raw) = fixture();
        // When both GPU planes agree but the previous order was not reversed.
        let result = compare(
            &f,
            (&rounded, &raw),
            (&rounded, &raw),
            Some((&rounded, &raw)),
        )
        .unwrap();
        // Then agreement alone does not certify independent token addressing.
        assert_eq!(result["permutation_and_unused_suffix_invariant"], false);
        assert_eq!(result["passed"], false);
    }

    #[test]
    fn comparison_when_reversed_tokens_match_their_ordinary_controls() {
        // Given exact two-token dots and a separately reversed input fixture.
        let (mut f, rounded, raw) = fixture();
        f.input.rotate_left(f.k);
        let mut reversed_values = rounded.clone();
        let mut reversed_raw = raw.clone();
        reversed_values.rotate_left(f.n);
        reversed_raw.rotate_left(f.n);
        // When reversed GPU outputs match ordinary and the original permutation.
        let result = compare(
            &f,
            (&reversed_values, &reversed_raw),
            (&reversed_values, &reversed_raw),
            Some((&rounded, &raw)),
        )
        .unwrap();
        // Then exact identity, permutation, rounding, and independent oracle pass.
        assert_eq!(result["passed"], true);
    }
}
