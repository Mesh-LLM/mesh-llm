//! FP64 logical partial-record oracle, independent of tiles, lanes and PTX.
use crate::entry_reference::bf16_to_f32;
use anyhow::{Result, ensure};

pub fn neutral() -> [f64; 258] {
    let mut record = [0.0; 258];
    record[0] = f64::NEG_INFINITY;
    record
}

pub struct Head<'a> {
    pub query: &'a [u16],
    pub keys: &'a [u16],
    pub values: &'a [u16],
    pub kv_head: usize,
    pub visible: usize,
    pub scale: f32,
}

pub fn record(head: Head<'_>, interval: std::ops::Range<usize>) -> Result<[f64; 258]> {
    ensure!(head.query.len() == 256 && head.kv_head < 4, "invalid head");
    ensure!(
        head.keys.len() == head.values.len() && head.keys.len().is_multiple_of(1024),
        "invalid KV extent"
    );
    ensure!(
        interval.start <= interval.end && interval.end <= head.keys.len() / 1024,
        "malformed interval"
    );
    ensure!(
        head.visible > 0 && head.visible <= head.keys.len() / 1024,
        "invalid causal limit"
    );
    ensure!(head.scale.is_finite() && head.scale > 0.0, "invalid scale");
    let end = interval.end.min(head.visible);
    if interval.start >= end {
        return Ok(neutral());
    }
    let mut scores = Vec::with_capacity(end - interval.start);
    for position in interval.start..end {
        let mut score = 0.0;
        for (channel, query) in head.query.iter().enumerate() {
            let key = head.keys[position * 1024 + head.kv_head * 256 + channel];
            score += f64::from(bf16_to_f32(*query)) * f64::from(bf16_to_f32(key));
        }
        score *= f64::from(head.scale);
        ensure!(score.is_finite(), "nonfinite visible QK");
        scores.push(score);
    }
    let mut result = neutral();
    result[0] = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (offset, score) in scores.into_iter().enumerate() {
        let probability = (score - result[0]).exp();
        result[1] += probability;
        for channel in 0..256 {
            let value = bf16_to_f32(
                head.values[(interval.start + offset) * 1024 + head.kv_head * 256 + channel],
            );
            ensure!(value.is_finite(), "nonfinite visible V");
            result[channel + 2] += probability * f64::from(value);
        }
    }
    Ok(result)
}
