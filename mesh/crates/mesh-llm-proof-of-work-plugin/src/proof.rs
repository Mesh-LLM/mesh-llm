//! The proof: a nonce for which SHA-256(tag || node ID || nonce) is below a
//! target. The 32-byte tag and the 32-byte node ID fill one block, so a miner
//! compresses that block once (the midstate) and each nonce costs one more
//! compression.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Hashes under this name can't be mistaken for another protocol's.
const TAG_NAME: &[u8] = b"mesh-llm peer evidence sha256 proof of work v1";
/// Bytes hashed per nonce: tag, node ID, nonce.
const MESSAGE_BYTES: u64 = 32 + 32 + 8;
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proof {
    pub nonce: u64,
}

fn tag() -> [u8; 32] {
    Sha256::digest(TAG_NAME).as_slice().try_into().unwrap()
}

/// The SHA-256 state after the first block: the tag and the node ID.
pub fn midstate(node_id: &[u8; 32]) -> [u32; 8] {
    let mut block = [0u8; 64];
    block[..32].copy_from_slice(&tag());
    block[32..].copy_from_slice(node_id);
    let mut state = IV;
    sha2::block_api::compress256(&mut state, &[block]);
    state
}

/// The second block: the nonce's little-endian bytes, padding and length.
fn nonce_block(nonce: u64) -> [u8; 64] {
    let mut block = [0u8; 64];
    block[..8].copy_from_slice(&nonce.to_le_bytes());
    block[8] = 0x80;
    block[56..].copy_from_slice(&(MESSAGE_BYTES * 8).to_be_bytes());
    block
}

pub fn hash(midstate: &[u32; 8], nonce: u64) -> [u8; 32] {
    let mut state = *midstate;
    sha2::block_api::compress256(&mut state, &[nonce_block(nonce)]);
    let mut out = [0u8; 32];
    for (bytes, word) in out.chunks_mut(4).zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// The first 64 bits of a hash, which the GPU ranks nonces by.
pub fn top(hash: &[u8; 32]) -> u64 {
    u64::from_be_bytes(hash[..8].try_into().unwrap())
}

/// Steps per bit of work that a target can express.
const STEPS: u32 = 16;
/// 2^(63 + k/16), rounded: the mantissa of a target whose exponent has k/16
/// as its fraction. Fixed numbers, so every platform builds the same target.
const MANTISSAS: [u64; STEPS as usize] = [
    9223372036854775808,
    9631725603661576981,
    10058158527438640871,
    10503471249702896438,
    10968499650544839023,
    11454116617628225966,
    11961233684655323370,
    12490802742373206726,
    13043817825332782212,
    13621316977754388159,
    14224384202002324189,
    14854151493325717732,
    15511800964685064948,
    16198567065652879633,
    16915738899553466671,
    17664662643191237676,
];

/// `bits` rounded to the nearest step the target can express. Exact:
/// multiplying and dividing by 16 lose nothing.
pub fn round_bits(bits: f64) -> f64 {
    (bits * f64::from(STEPS)).round() / f64::from(STEPS)
}

/// The target for `bits` of work: 2^(256 - bits), as a big-endian number. A
/// hash below it takes 2^bits attempts on average. `bits` counts in steps of
/// 1/16 and rounds to the nearest; from there the target is built with
/// integers only, so a proof is valid or not the same way everywhere.
pub fn target(bits: f64) -> [u8; 32] {
    // Exact: multiplying by 16 and rounding lose nothing.
    let steps = (bits * f64::from(STEPS)).round();
    if steps <= 0.0 {
        return [0xff; 32];
    }
    // 256 - bits as whole bits and a fraction of k/16; at most 128 bits of
    // work keeps the exponent at 128 or more.
    let exponent = 256 * STEPS - steps as u32;
    let (whole, k) = (exponent / STEPS, exponent % STEPS);
    // The mantissa is 2^63 to 2^64, so it fills bits whole - 63 up to whole.
    let mut target = [0u8; 32];
    let low_byte = (whole - 63) / 8;
    let shifted = u128::from(MANTISSAS[k as usize]) << ((whole - 63) % 8);
    for (i, byte) in shifted.to_le_bytes().iter().take(9).enumerate() {
        if let Some(slot) = 31usize.checked_sub(low_byte as usize + i) {
            target[slot] = *byte;
        }
    }
    target
}

/// The work a hash shows: 256 - log2(hash), in bits. Only for reading:
/// validity compares the hash with the target.
pub fn work_bits(hash: &[u8; 32]) -> f64 {
    let value = hash.iter().fold(0.0, |v, &b| v * 256.0 + b as f64);
    if value == 0.0 {
        256.0
    } else {
        256.0 - value.log2()
    }
}

pub fn parse_node_id(node_id: &str) -> Result<[u8; 32], String> {
    hex::decode(node_id)
        .ok()
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| format!("node ID {node_id:?} is not 32 hex-encoded bytes"))
}

/// Accepts `evidence` from `node_id` if its hash is below the target for
/// `required_bits`. The hash covers the authenticated node ID, so a proof
/// can't be copied to another node.
pub fn check(node_id: &str, evidence: Value, required_bits: f64) -> Result<(), String> {
    let node = parse_node_id(node_id)?;
    let proof: Proof =
        serde_json::from_value(evidence).map_err(|error| format!("malformed proof: {error}"))?;
    let hash = hash(&midstate(&node), proof.nonce);
    if hash >= target(required_bits) {
        return Err(format!(
            "proof shows {:.2} bits of work, {required_bits:.2} required",
            work_bits(&hash)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_midstate_shortcut_equals_hashing_the_whole_message() {
        let node = [7u8; 32];
        let nonce: u64 = 0x0123_4567_89ab_cdef;
        let mut message = tag().to_vec();
        message.extend(node);
        message.extend(nonce.to_le_bytes());
        assert_eq!(
            hash(&midstate(&node), nonce).as_slice(),
            Sha256::digest(&message).as_slice()
        );
    }

    #[test]
    fn whole_bits_give_a_power_of_two_target() {
        let mut expected = [0u8; 32];
        expected[1] = 1; // 2^240
        assert_eq!(target(16.0), expected);
        assert_eq!(target(0.0), [0xff; 32]);
        assert_eq!(target(1e-15), [0xff; 32]);
    }

    #[test]
    fn more_bits_give_a_lower_target_in_fine_steps() {
        let steps: Vec<[u8; 32]> = (0..=8).map(|i| target(40.0 + i as f64 / 4.0)).collect();
        assert!(steps.windows(2).all(|pair| pair[1] < pair[0]));
        // A quarter bit is a factor of 2^0.25 in work. At 40 bits the first
        // 64 bits of the target hold 24 bits of it, so compare to ~1e-7.
        let top = |t: &[u8; 32]| u64::from_be_bytes(t[..8].try_into().unwrap()) as f64;
        let ratio = top(&steps[0]) / top(&steps[1]);
        assert!((ratio - 2f64.powf(0.25)).abs() < 1e-6);
    }

    #[test]
    fn bits_round_to_sixteenths_and_the_table_steps_evenly() {
        // 42.3 * 16 = 676.8, so 42.3 means 677/16 = 42.3125.
        assert_eq!(target(42.3), target(42.3125));
        assert_ne!(target(42.3), target(42.25));
        // The smallest step and the most work stay inside 256 bits.
        assert_eq!(target(1.0 / 16.0)[..8], MANTISSAS[15].to_be_bytes());
        let mut most = [0u8; 32];
        most[15] = 1; // 2^128
        assert_eq!(target(128.0), most);
        let step = 2f64.powf(1.0 / 16.0);
        let next = MANTISSAS.iter().skip(1).copied().chain([u64::MAX]);
        for (low, high) in MANTISSAS.iter().zip(next) {
            assert!((high as f64 / *low as f64 - step).abs() < 1e-9);
        }
    }

    #[test]
    fn work_bits_reads_back_the_target() {
        for bits in [8.0, 20.5, 42.0, 63.75] {
            assert!((work_bits(&target(bits)) - bits).abs() < 1e-6);
        }
    }
}
