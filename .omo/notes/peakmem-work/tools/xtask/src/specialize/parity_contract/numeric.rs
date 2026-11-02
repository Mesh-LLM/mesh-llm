//! Exact finite-binary64 reduction for the registered log-t statistic.
//!
//! Mathematical contract: CPython 3.15 statistics.fmean, _ss, and
//! _float_sqrt_of_frac. This implementation uses exact midpoint comparisons
//! rather than CPython's round-to-odd square-root algorithm.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

fn ratio(value: f64) -> BigRational {
    match BigRational::from_float(value) {
        Some(value) => value,
        None => unreachable!("registered reduction requires finite binary64 inputs"),
    }
}

/// Round the exact sum once, including ties to even across cancellation.
/// Registered inputs are finite logs of positive finite binary64 ratios,
/// with at most seven terms, so neither partial nor final sums overflow.
pub(crate) fn fsum(values: &[f64]) -> f64 {
    let total: BigRational = values.iter().map(|&value| ratio(value)).sum();
    match total.to_f64() {
        Some(value) => value,
        None => unreachable!("a finite rational converts to binary64"),
    }
}

pub(crate) fn fmean(values: &[f64]) -> f64 {
    // Deliberately round before division, as statistics.fmean does.
    fsum(values) / values.len() as f64
}

pub(crate) fn stdev(values: &[f64]) -> f64 {
    let n = BigInt::from(values.len());
    let mut sum = BigRational::zero();
    let mut squares = BigRational::zero();
    for &value in values {
        let value = ratio(value);
        squares += &value * &value;
        sum += value;
    }
    // Exact sample variance: (sum(x*x) - sum(x)**2/n)/(n-1).
    let variance = (squares - &sum * &sum / n.clone()) / (n - 1);
    sqrt_fraction(&variance)
}

/// Correctly round sqrt(value) without first rounding value to binary64.
pub(crate) fn sqrt_fraction(value: &BigRational) -> f64 {
    assert!(value >= &BigRational::zero());
    if value.is_zero() {
        return 0.0;
    }
    // Positive finite binary64 bit patterns are ordered like their values.
    // Find adjacent representable values enclosing the exact square root.
    let mut lower = 0_u64;
    let mut upper = f64::INFINITY.to_bits();
    while upper - lower > 1 {
        let middle = lower + (upper - lower) / 2;
        let candidate = ratio(f64::from_bits(middle));
        if &candidate * &candidate <= *value {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let low = ratio(f64::from_bits(lower));
    // The successor of MAX for rounding purposes is the exact value 2**1024.
    let high = if upper == f64::INFINITY.to_bits() {
        BigRational::from_integer(BigInt::from(1) << 1024_usize)
    } else {
        ratio(f64::from_bits(upper))
    };
    let midpoint = (low + high) / BigInt::from(2);
    let boundary = &midpoint * &midpoint;
    let round_up = value > &boundary || (value == &boundary && lower & 1 != 0);
    f64::from_bits(if round_up { upper } else { lower })
}
