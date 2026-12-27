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
    /// Share of GPU time to use while mining.
    pub share: f64,
    pub proof_file: Option<PathBuf>,
    pub backend: BackendChoice,
}

/// The best (lowest) 64-bit hash prefix a search found, and its nonce.
pub struct Batch {
    pub top: u64,
    pub nonce: u64,
    /// Device time the search took.
    pub gpu_time: Duration,
}

pub trait Backend {
    fn name(&self) -> String;
    fn batch_size(&self) -> u64;
    fn search(&self, midstate: &[u32; 8], start: u64) -> Result<Batch, String>;
}

struct Cpu;

impl Backend for Cpu {
    fn name(&self) -> String {
        "CPU (one thread)".into()
    }
    fn batch_size(&self) -> u64 {
        1 << 16
    }
    fn search(&self, midstate: &[u32; 8], start: u64) -> Result<Batch, String> {
        let started = Instant::now();
        let (top, nonce) = (0..self.batch_size())
            .map(|i| start.wrapping_add(i))
            .map(|nonce| (proof::top(&proof::hash(midstate, nonce)), nonce))
            .min()
            .unwrap();
        Ok(Batch {
            top,
            nonce,
            gpu_time: started.elapsed(),
        })
    }
}

/// Where to mine, named as mesh names its native runtime backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackendChoice {
    /// The best GPU backend this machine has, in mesh's order: CUDA, then
    /// Metal. The CPU is never picked: it would take weeks.
    Auto,
    Cuda,
    Metal,
    /// For development and tests.
    Cpu,
}

impl std::str::FromStr for BackendChoice {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "unknown backend {other} (auto, cuda, metal or cpu)"
            )),
        }
    }
}

/// Nonces per Metal dispatch: a few milliseconds on a recent Apple GPU, so
/// pausing between dispatches holds a share of GPU time finely.
#[cfg(target_os = "macos")]
const METAL_GROUPS: usize = 1 << 14;
/// Blocks per CUDA launch, 134M nonces: about 7 ms on an RTX 4090 and 35 ms
/// on an RTX 3060.
const CUDA_GROUPS: u32 = 1 << 14;

fn cuda() -> Result<Box<dyn Backend>, String> {
    Ok(Box::new(crate::cuda::Cuda::new(CUDA_GROUPS)?))
}

fn metal() -> Result<Box<dyn Backend>, String> {
    #[cfg(target_os = "macos")]
    return Ok(Box::new(crate::metal::Metal::new(METAL_GROUPS)?));
    #[cfg(not(target_os = "macos"))]
    Err("Metal is only available on macOS".into())
}

fn backend(choice: BackendChoice) -> Result<Box<dyn Backend>, String> {
    match choice {
        BackendChoice::Cuda => cuda(),
        BackendChoice::Metal => metal(),
        BackendChoice::Cpu => Ok(Box::new(Cpu)),
        BackendChoice::Auto => cuda().or_else(|cuda_error| {
            metal().map_err(|metal_error| {
                format!(
                    "no GPU backend: CUDA: {cuda_error}; Metal: {metal_error} \
                     (--backend cpu mines on the CPU)"
                )
            })
        }),
    }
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
    let backend = backend(config.backend)?;
    eprintln!(
        "{NAME}: preparing your node for discovery… mining on {} for {:.2} bits of work",
        backend.name(),
        config.bits
    );
    let started = Instant::now();
    let mut last_log = started;
    let mut hashes = 0u64;
    let mut best = u64::MAX;
    let mut start = random_start();
    loop {
        let batch = backend.search(&midstate, start)?;
        start = start.wrapping_add(backend.batch_size());
        hashes += backend.batch_size();
        let rate = hashes as f64 / started.elapsed().as_secs_f64();
        if batch.top <= best {
            best = batch.top;
            // The GPU ranks by the first 64 bits; recheck the whole hash.
            let hash = proof::hash(&midstate, batch.nonce);
            if hash < target {
                eprintln!(
                    "{NAME}: proof of work done after {:.0} min",
                    started.elapsed().as_secs_f64() / 60.0
                );
                if let Some(file) = &config.proof_file
                    && let Err(error) = save(file, node_id, batch.nonce)
                {
                    eprintln!("{NAME}: could not save the proof: {error}");
                }
                return Ok(Proof { nonce: batch.nonce });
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
        if config.share < 1.0 {
            std::thread::sleep(batch.gpu_time.mul_f64((1.0 - config.share) / config.share));
        }
    }
}
