//! Mining this node's proof until it shows the required work. The proof is
//! saved, so a restart returns it at once instead of mining again.

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::NAME;
use crate::proof::{self, Proof};
use serde::{Deserialize, Serialize};

pub struct MineConfig {
    /// The work to mine for, in bits: what buyers require.
    pub bits: f64,
    pub proof_file: Option<PathBuf>,
}

/// Nonces hashed between checks of the best one.
const BATCH: u64 = 1 << 16;

/// The lowest 64-bit hash prefix among `BATCH` nonces from `start`, and its
/// nonce.
fn search(midstate: &[u32; 8], start: u64) -> (u64, u64) {
    (0..BATCH)
        .map(|i| start.wrapping_add(i))
        .map(|nonce| (proof::top(&proof::hash(midstate, nonce)), nonce))
        .min()
        .unwrap()
}

#[derive(Serialize, Deserialize)]
struct Saved {
    node_id: String,
    nonce: u64,
}

/// The nonce saved in `file` if it is a proof for `node_id` below `target`.
/// A missing file is the normal first run; anything else unusable says why.
fn saved_proof(file: &PathBuf, node_id: &str, midstate: &[u32; 8], bits: f64) -> Option<u64> {
    let bytes = std::fs::read(file).ok()?;
    let ignoring = |reason: String| {
        eprintln!(
            "{NAME}: ignoring the saved proof in {}: {reason}",
            file.display()
        );
    };
    let saved: Saved = match serde_json::from_slice(&bytes) {
        Ok(saved) => saved,
        Err(error) => {
            ignoring(format!("unreadable ({error})"));
            return None;
        }
    };
    if saved.node_id != node_id {
        ignoring(format!("it is for node {}", saved.node_id));
        return None;
    }
    let hash = proof::hash(midstate, saved.nonce);
    if hash >= proof::target(bits) {
        let shows = proof::work_bits(&hash);
        ignoring(format!(
            "it shows {shows:.2} bits of work, {bits:.2} required"
        ));
        return None;
    }
    Some(saved.nonce)
}

/// Writes through a temporary file, so a crash never leaves half a proof.
fn save(file: &PathBuf, node_id: &str, nonce: u64) -> std::io::Result<()> {
    if let Some(directory) = file.parent() {
        std::fs::create_dir_all(directory)?;
    }
    let temporary = file.with_added_extension("tmp");
    let mut out = std::fs::File::create(&temporary)?;
    out.write_all(&serde_json::to_vec(&Saved {
        node_id: node_id.into(),
        nonce,
    })?)?;
    // On disk before the rename, so a power cut leaves the old file or this one.
    out.sync_all()?;
    std::fs::rename(temporary, file)
}

/// A random starting nonce, so restarts don't search the same range again.
fn random_start() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(Instant::now())
}

/// How often to log progress when no better hash came along.
const PROGRESS_EVERY: Duration = Duration::from_secs(60);

/// The proof for `node_id` (hex) that shows `config.bits` of work: the saved
/// one if it does, else one mined now and saved.
pub fn run(node_id: &str, config: &MineConfig) -> Result<Proof, String> {
    let midstate = proof::midstate(&proof::parse_node_id(node_id)?);
    let target = proof::target(config.bits);
    match &config.proof_file {
        Some(file) => {
            if let Some(nonce) = saved_proof(file, node_id, &midstate, config.bits) {
                eprintln!("{NAME}: publishing the saved proof");
                return Ok(Proof { nonce });
            }
        }
        None => eprintln!("{NAME}: no home directory, so the proof won't be saved"),
    }
    eprintln!(
        "{NAME}: preparing your node for discovery… mining on one CPU thread for {:.2} bits of work",
        config.bits
    );
    let started = Instant::now();
    let mut last_log = started;
    let mut hashes = 0u64;
    let mut best = u64::MAX;
    let mut start = random_start();
    loop {
        let (top, nonce) = search(&midstate, start);
        start = start.wrapping_add(BATCH);
        hashes += BATCH;
        let rate = hashes as f64 / started.elapsed().as_secs_f64();
        if top <= best {
            best = top;
            // The search ranks by the first 64 bits; recheck the whole hash.
            let hash = proof::hash(&midstate, nonce);
            if hash < target {
                eprintln!(
                    "{NAME}: proof of work done after {:.0} min",
                    started.elapsed().as_secs_f64() / 60.0
                );
                if let Some(file) = &config.proof_file
                    && let Err(error) = save(file, node_id, nonce)
                {
                    eprintln!("{NAME}: could not save the proof: {error}");
                }
                return Ok(Proof { nonce });
            }
        }
        if last_log.elapsed() >= PROGRESS_EVERY {
            // Each hash is a fresh draw, so the expected time never shrinks.
            eprintln!(
                "{NAME}: {:.0} min elapsed · About {:.0} min on average at this speed ({:.2} GH/s)",
                started.elapsed().as_secs_f64() / 60.0,
                config.bits.exp2() / rate / 60.0,
                rate / 1e9
            );
            last_log = Instant::now();
        }
    }
}
