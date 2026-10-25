//! Archived traversal and exact reductions certified by independent bit fixtures.
use super::model::{Profile, ScenarioKey, Verdict};

#[path = "numeric.rs"]
pub(super) mod numeric;

/// Independent CPython fixtures passed on macOS arm64 and Carrack Linux x86_64.
/// See KNOWLEDGE/evidence/parity4-20261025/statistics-certification.md.
pub const VERIFIED: bool = true;
pub const CONTRACT: &str = "python-random-1393-bootstrap10000-exact-rational-logt-v3";

/// stats.py insertion order. Info metrics also consume bootstrap draws when usable.
pub const METRICS: [(&str, bool); 12] = [
    ("target_prefill_ms", false),
    ("ttft_ms", false),
    ("decode_tok_s", true),
    ("full_request_ms", false),
    ("draft_prefill_ms", false),
    ("mtp_round_ms", false),
    ("peak_mem_mib", false),
    ("graph_captures", false),
    ("graph_replays", false),
    ("alloc_count", false),
    ("transfer_count", false),
    ("sync_count", false),
];

pub fn cell_name(key: &ScenarioKey) -> String {
    let profile = match key.profile {
        Profile::Bf16Off => "mtp0-bf16",
        Profile::Bf16Mtp1 => "mtp1-bf16",
        Profile::Bf16Mtp4 => "mtp4-bf16",
        Profile::Fp8Off => "mtp0-fp8",
        Profile::Fp8Mtp1 => "mtp1-fp8",
        Profile::Fp8Mtp4 => "mtp4-fp8",
        Profile::Fastest => "fastest",
    };
    format!("{profile},in={}", key.input_tokens)
}

#[derive(Clone)]
pub struct PythonRandom {
    state: [u32; 624],
    index: usize,
}

impl PythonRandom {
    pub fn new(seed: u32) -> Self {
        let mut result = Self {
            state: [0; 624],
            index: 624,
        };
        result.state[0] = 19_650_218;
        for i in 1..624 {
            result.state[i] = 1_812_433_253_u32
                .wrapping_mul(result.state[i - 1] ^ (result.state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for _ in 0..624 {
            result.state[i] = (result.state[i]
                ^ (result.state[i - 1] ^ (result.state[i - 1] >> 30)).wrapping_mul(1_664_525))
            .wrapping_add(seed);
            i += 1;
            if i == 624 {
                result.state[0] = result.state[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            result.state[i] = (result.state[i]
                ^ (result.state[i - 1] ^ (result.state[i - 1] >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                result.state[0] = result.state[623];
                i = 1;
            }
        }
        result.state[0] = 0x8000_0000;
        result
    }

    fn word(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// CPython random() takes 27 then 26 significant bits, not getrandbits(53).
    pub fn random(&mut self) -> f64 {
        let a = u64::from(self.getrandbits(27));
        let b = u64::from(self.getrandbits(26));
        ((a << 26) + b) as f64 / 9_007_199_254_740_992.0
    }

    /// CPython's single-word getrandbits path, for widths 1..=32.
    pub(super) fn getrandbits(&mut self, bits: u32) -> u32 {
        self.word() >> (32 - bits)
    }
}

pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

pub fn intervals(ratios: &[f64], rng: &mut PythonRandom) -> ([f64; 2], [f64; 2]) {
    let n = ratios.len();
    let mut resampled = Vec::with_capacity(10_000);
    let mut chosen = vec![0.0; n];
    for _ in 0..10_000 {
        for value in &mut chosen {
            *value = ratios[(rng.random() * n as f64) as usize];
        }
        resampled.push(median(&chosen));
    }
    resampled.sort_by(f64::total_cmp);
    let logs: Vec<_> = ratios.iter().map(|r| r.ln()).collect();
    let mean = numeric::fmean(&logs);
    // Bounded two-pair diagnostics use df1, final seven-pair qualification uses df6.
    let critical = match n {
        2 => 12.706,
        3 => 4.303,
        4 => 3.182,
        5 => 2.776,
        6 => 2.571,
        7 => 2.447,
        _ => unreachable!("frozen pair count"),
    };
    let half = critical * numeric::stdev(&logs) / (n as f64).sqrt();
    (
        [resampled[250], resampled[9749]],
        [(mean - half).exp(), (mean + half).exp()],
    )
}

pub fn verdict(point: f64, boot: [f64; 2], t: [f64; 2]) -> Verdict {
    let lo = boot[0].min(t[0]);
    let hi = boot[1].max(t[1]);
    if point <= 1.0 && 1.0 / hi >= 0.97 {
        Verdict::Pass
    } else if lo > 1.0 {
        Verdict::Fail
    } else {
        Verdict::Incomplete
    }
}
