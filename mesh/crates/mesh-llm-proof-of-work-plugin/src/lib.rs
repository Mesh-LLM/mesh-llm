//! A proof-of-work peer evidence plugin (host capability `peer_evidence.v1`):
//! a node running it relays, lists and routes only to providers that
//! published enough proof of work for their node ID, and with `--mine` it
//! mines and publishes this node's own proof. `mesh-llm` serves it as a
//! built-in (`mesh-llm --plugin proof-of-work`); see the README for when.
//!
//! The proof is a nonce for which SHA-256 of a domain tag, the node ID and
//! the nonce is below a target; `--bits` (default 42) sets the target as bits
//! of work (2^bits hashes on average, in steps of 1/16). Hashing the
//! provider's authenticated node ID means a proof cannot be copied to another
//! node. `--bits` is both what a node requires of providers and what it mines
//! to, so every node in a mesh needs the same value: a buyer that requires
//! more rejects the provider, and only the buyer's log says why.
//!
//! Mining runs on one GPU, through CUDA on NVIDIA GPUs (the first one CUDA
//! lists; set `CUDA_VISIBLE_DEVICES` to pick another) or Metal on macOS,
//! picked in mesh's backend order unless `--backend cuda|metal|cpu` names
//! one. AMD and Intel GPUs are not supported. Each driver is loaded at
//! runtime and compiles the kernel (`native/`) for its GPU, so neither
//! building nor running needs a GPU toolchain. It mines until the proof shows
//! `--bits` of work, using `--gpu-share` of GPU time, then publishes and
//! stops. Each bit doubles the time: 42 bits take about 30 minutes on an
//! Apple M3 Max and a few minutes on an RTX 4090, and the log estimates it as
//! mining runs. The proof is kept next to the node key
//! (`~/.mesh-llm/key.proof-of-work.json`, or beside `MESH_LLM_NODE_KEY_PATH`),
//! or in `--proof-file`; a restart publishes it at once.

mod cuda;
#[cfg(target_os = "macos")]
mod metal;
mod miner;
mod proof;

use anyhow::{Context, Result, bail, ensure};
use mesh_llm_plugin::peer_evidence::{
    self, PeerEvidenceVerificationRequest, peer_evidence_verifier,
};
use mesh_llm_plugin::{
    OperationRouter, PluginContext, PluginMetadata, PluginRuntime, SimplePlugin,
    json_schema_operation, mesh_event_local_accepting, mesh_event_local_standby, operation,
    plugin_manifest, plugin_server_info, proto,
};
use miner::{BackendChoice, MineConfig};
use proof::Proof;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The name `mesh-llm` serves this plugin under.
pub const PLUGIN_ID: &str = "proof-of-work";
const NAME: &str = PLUGIN_ID;
const NAMESPACE: &str = "mesh.proof_of_work.v1";
const HANDLER: &str = "verify_proof_of_work";
/// About 30 minutes of an Apple M3 Max GPU at full speed (2.4 GH/s).
pub const DEFAULT_BITS: f64 = 42.0;
/// Full speed: buyers that require proof of work admit the node only once
/// its proof is done.
const DEFAULT_GPU_SHARE: f64 = 1.0;
/// There are 2^64 nonces, so no more work than this can be mined.
pub const MAX_BITS: f64 = 64.0;
/// A proof never expires, and the host caches verdicts per node ID and
/// evidence, so any verdict can stand for a long time.
const VERDICT_LIFETIME_SECS: u64 = 365 * 24 * 60 * 60;
/// How long to wait before publishing again when the host isn't ready.
const PUBLISH_RETRY: Duration = Duration::from_secs(2);

struct Settings {
    required_bits: f64,
    mine: Option<MineConfig>,
}

/// The node key's path as mesh-llm-identity resolves it (`node_key.rs`):
/// `MESH_LLM_NODE_KEY_PATH`, where an empty value counts as unset, else
/// `~/.mesh-llm/key`.
fn node_key_path(
    override_path: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    match override_path.filter(|path| !path.is_empty()) {
        Some(path) => Some(path.into()),
        None => Some(home?.join(".mesh-llm").join("key")),
    }
}

/// The proof belongs to the node key, so it goes next to it: two nodes on
/// one machine have keys of their own (`MESH_LLM_NODE_KEY_PATH`).
fn default_proof_file(node_key: &std::path::Path) -> PathBuf {
    node_key.with_added_extension("proof-of-work.json")
}

/// `default_file` is where the proof goes without `--proof-file`.
fn settings(
    args: impl IntoIterator<Item = String>,
    default_file: Option<PathBuf>,
) -> Result<Settings> {
    // `--flag=value` reads as `--flag value`.
    let mut args = args.into_iter().flat_map(|arg| match arg.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => vec![flag.into(), value.into()],
        _ => vec![arg],
    });
    let (mut bits, mut mine, mut share, mut proof_file, mut backend) = (
        DEFAULT_BITS,
        false,
        DEFAULT_GPU_SHARE,
        default_file,
        BackendChoice::Auto,
    );
    let mut mining_flag = None;
    let number = |flag: &str, value: Option<String>| -> Result<f64> {
        value
            .with_context(|| format!("{flag} needs a value"))?
            .parse()
            .with_context(|| format!("{flag} must be a number"))
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bits" => bits = number("--bits", args.next())?,
            "--mine" => mine = true,
            "--gpu-share" => share = number("--gpu-share", args.next())?,
            "--proof-file" => {
                proof_file = Some(args.next().context("--proof-file needs a path")?.into())
            }
            "--backend" => {
                backend = args
                    .next()
                    .context("--backend needs a name")?
                    .parse()
                    .map_err(anyhow::Error::msg)?
            }
            other => bail!("unknown argument {other}"),
        }
        if matches!(arg.as_str(), "--gpu-share" | "--proof-file" | "--backend") {
            mining_flag = Some(arg);
        }
    }
    if let Some(flag) = mining_flag {
        ensure!(mine, "{flag} only applies with --mine");
    }
    ensure!(
        (0.0..=MAX_BITS).contains(&bits),
        "--bits must be between 0 and {MAX_BITS}"
    );
    ensure!(
        (0.01..=1.0).contains(&share),
        "--gpu-share must be between 0.01 and 1"
    );
    // The value the target uses (in steps of 1/16), so logs and reasons show it.
    let bits = proof::round_bits(bits);
    Ok(Settings {
        required_bits: bits,
        mine: mine.then_some(MineConfig {
            bits,
            share,
            proof_file,
            backend,
        }),
    })
}

fn verdict(request: PeerEvidenceVerificationRequest, required_bits: f64, now: u64) -> Value {
    let outcome = proof::check(&request.node_id, request.evidence, required_bits);
    json!({
        "accepted": outcome.is_ok(),
        "valid_until": now.saturating_add(VERDICT_LIFETIME_SECS),
        "reason": outcome.err(),
    })
}

fn manifest() -> proto::PluginManifest {
    plugin_manifest()
        .item(peer_evidence_verifier(NAMESPACE, HANDLER))
        .item(operation::<PeerEvidenceVerificationRequest>(
            HANDLER,
            "Verify a provider's proof of work",
        ))
        // On start the host sends one of these, carrying this node's ID.
        .item(mesh_event_local_accepting())
        .item(mesh_event_local_standby())
        .build()
}

fn verifier(bits: f64) -> OperationRouter {
    let mut router = OperationRouter::new();
    router.add_json::<PeerEvidenceVerificationRequest, Value, _>(
        json_schema_operation::<PeerEvidenceVerificationRequest>(
            HANDLER,
            "Verify a provider's proof of work",
        ),
        move |request, _| {
            Box::pin(async move {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_err(anyhow::Error::from)?
                    .as_secs();
                let node_id = request.node_id.clone();
                let decided = verdict(request, bits, now);
                // The host logs the reason only at debug level, and caches the
                // verdict, so this is about one line per provider and proof.
                if let Some(reason) = decided["reason"].as_str() {
                    let short = node_id.get(..10).unwrap_or(&node_id);
                    eprintln!("{NAME}: hiding provider {short}: {reason}");
                }
                Ok(decided)
            })
        },
    );
    router
}

/// Mines on a thread of its own and publishes what it hands over, retrying
/// while the host isn't ready for the request.
fn start_mining(context: PluginContext<'static>, node_id: String, config: Arc<MineConfig>) {
    let (found, proof) = tokio::sync::oneshot::channel::<Proof>();
    tokio::spawn(async move {
        // Dropped without a proof when mining fails, which it logs.
        let Ok(proof) = proof.await else { return };
        let nonce = proof.nonce;
        let evidence = json!({ "evidence": proof });
        loop {
            let result: Result<Value> = context
                .request_host("PublishPeerEvidence", evidence.clone())
                .await;
            match result {
                Ok(_) => {
                    break eprintln!(
                        "{NAME}: proof published (nonce {nonce}); buyers can now discover this node"
                    );
                }
                Err(error) => {
                    eprintln!("{NAME}: publishing failed, retrying: {error:#}");
                    tokio::time::sleep(PUBLISH_RETRY).await;
                }
            }
        }
    });
    std::thread::spawn(move || match miner::run(&node_id, &config) {
        Ok(proof) => {
            let _ = found.send(proof);
        }
        Err(error) => eprintln!(
            "{NAME}: not mining, so buyers that require proof of work won't admit this node: {error}"
        ),
    });
}

/// Serves the plugin over the host's plugin protocol with `args`, the
/// flags described in the crate docs.
pub async fn run(args: Vec<String>) -> Result<()> {
    let default_file = node_key_path(
        std::env::var_os("MESH_LLM_NODE_KEY_PATH"),
        std::env::home_dir(),
    )
    .map(|key| default_proof_file(&key));
    let Settings {
        required_bits,
        mine,
    } = settings(args, default_file)?;
    let mine = mine.map(Arc::new);
    let metadata = PluginMetadata::new(
        NAME,
        env!("CARGO_PKG_VERSION"),
        plugin_server_info(
            NAME,
            env!("CARGO_PKG_VERSION"),
            "Proof of work",
            "Admits providers that published a proof of work",
            None::<String>,
        ),
    )
    .with_manifest(manifest());
    let started = Arc::new(AtomicBool::new(false));
    let plugin = SimplePlugin::new(metadata)
        .with_operation_router(verifier(required_bits))
        .on_initialize(|request, _| {
            Box::pin(async move {
                let required = peer_evidence::HOST_CAPABILITY;
                if !request.host_capabilities.iter().any(|c| c == required) {
                    return Err(
                        anyhow::anyhow!("{NAME} requires a host supporting {required}").into(),
                    );
                }
                Ok(())
            })
        })
        .on_mesh_event(move |event, context| {
            let (started, mine) = (started.clone(), mine.clone());
            let context = context.owned();
            Box::pin(async move {
                if let Some(config) = mine
                    && !event.local_peer_id.is_empty()
                    && !started.swap(true, Ordering::SeqCst)
                {
                    start_mining(context, event.local_peer_id, config);
                }
                Ok(())
            })
        });
    PluginRuntime::run(plugin).await
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODE: &str = "1f0e7c8d2b6a4e3f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f";
    const OTHER: &str = "2f0e7c8d2b6a4e3f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f";
    const BITS: f64 = 12.0;

    fn request(node_id: &str, evidence: Value) -> PeerEvidenceVerificationRequest {
        PeerEvidenceVerificationRequest {
            mesh_id: "mesh".into(),
            node_id: node_id.into(),
            evidence,
        }
    }

    fn hash_for(node_id: &str, nonce: u64) -> [u8; 32] {
        proof::hash(
            &proof::midstate(&proof::parse_node_id(node_id).unwrap()),
            nonce,
        )
    }

    fn solve(node_id: &str, bits: f64) -> Proof {
        let target = proof::target(bits);
        Proof {
            nonce: (0..)
                .find(|&nonce| hash_for(node_id, nonce) < target)
                .unwrap(),
        }
    }

    fn mine_config(proof_file: Option<std::path::PathBuf>) -> MineConfig {
        MineConfig {
            bits: BITS,
            share: 1.0,
            proof_file,
            backend: BackendChoice::Cpu,
        }
    }

    #[test]
    fn a_solved_proof_is_accepted() {
        let proof = serde_json::to_value(solve(NODE, BITS)).unwrap();
        let result = verdict(request(NODE, proof), BITS, 100);
        assert_eq!(result["accepted"], true);
        assert_eq!(result["valid_until"], 100 + VERDICT_LIFETIME_SECS);
        assert!(result["reason"].is_null());
    }

    #[test]
    fn a_proof_copied_to_another_node_is_rejected() {
        // Find a proof that does not happen to hold for the other node too.
        let target = proof::target(BITS);
        let nonce = (0..)
            .find(|&n| hash_for(NODE, n) < target && hash_for(OTHER, n) >= target)
            .unwrap();
        let result = verdict(request(OTHER, json!({ "nonce": nonce })), BITS, 0);
        assert_eq!(result["accepted"], false);
        assert!(result["reason"].as_str().unwrap().contains("bits of work"));
    }

    #[test]
    fn a_proof_below_the_required_work_is_rejected() {
        let target = proof::target(BITS);
        let nonce = (0..).find(|&n| hash_for(NODE, n) >= target).unwrap();
        let result = verdict(request(NODE, json!({ "nonce": nonce })), BITS, 0);
        assert_eq!(result["accepted"], false);
        assert!(
            result["reason"]
                .as_str()
                .unwrap()
                .contains("12.00 required")
        );
    }

    #[test]
    // The host itself rejects a provider that published no evidence.
    fn malformed_or_unidentified_evidence_is_rejected_with_a_reason() {
        let malformed = verdict(request(NODE, json!({ "nonce": "x" })), BITS, 0);
        assert!(
            malformed["reason"]
                .as_str()
                .unwrap()
                .starts_with("malformed proof")
        );
        let bad_id = verdict(request("peer", json!({ "nonce": 1 })), BITS, 0);
        assert_eq!(bad_id["accepted"], false);
        assert!(
            bad_id["reason"]
                .as_str()
                .unwrap()
                .contains("not 32 hex-encoded bytes")
        );
    }

    #[test]
    fn the_result_is_a_valid_verdict_and_the_proof_fits_the_evidence_limit() {
        let proof = serde_json::to_value(solve(NODE, BITS)).unwrap();
        let decoded: peer_evidence::PeerEvidenceVerificationResult =
            serde_json::from_value(verdict(request(NODE, proof), BITS, 1)).unwrap();
        assert!(decoded.accepted && decoded.valid_until > 1);
        let largest = Proof { nonce: u64::MAX };
        assert!(serde_json::to_vec(&largest).unwrap().len() <= peer_evidence::MAX_EVIDENCE_BYTES);
    }

    #[test]
    fn the_manifest_declares_a_valid_verifier() {
        let manifest = manifest();
        let declaration = peer_evidence::validate_manifest(&manifest)
            .unwrap()
            .unwrap();
        assert_eq!(declaration.namespace, NAMESPACE);
        assert_eq!(declaration.handler, HANDLER);
    }

    #[test]
    fn settings_default_to_verifying_only_and_mine_to_the_same_threshold() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let default_file = Some(PathBuf::from("/home/node/.mesh-llm/proof-of-work.json"));
        let buyer = settings(args(&[]), default_file.clone()).unwrap();
        assert_eq!(buyer.required_bits, DEFAULT_BITS);
        assert!(buyer.mine.is_none());
        let seller = settings(args(&["--mine"]), default_file.clone()).unwrap();
        let mine = seller.mine.unwrap();
        assert_eq!((mine.bits, mine.share), (DEFAULT_BITS, DEFAULT_GPU_SHARE));
        assert_eq!(mine.proof_file, default_file);
        assert_eq!(mine.backend, BackendChoice::Auto);
        let custom = settings(
            args(&[
                "--mine",
                "--bits",
                "30.3",
                "--proof-file",
                "/srv/proof.json",
                "--backend",
                "cuda",
            ]),
            default_file.clone(),
        )
        .unwrap();
        let mine = custom.mine.unwrap();
        assert_eq!(mine.bits, 30.3125); // the nearest 1/16
        assert_eq!(mine.backend, BackendChoice::Cuda);
        assert_eq!(mine.proof_file, Some(PathBuf::from("/srv/proof.json")));
        assert!(settings(args(&["--mine", "--gpu-share", "0"]), default_file.clone()).is_err());
        assert!(
            settings(
                args(&["--mine", "--backend", "opencl"]),
                default_file.clone()
            )
            .is_err()
        );
        // `--flag=value` works too, and mining flags need --mine.
        let equals = settings(args(&["--mine", "--bits=40"]), default_file.clone()).unwrap();
        assert_eq!(equals.mine.unwrap().bits, 40.0);
        let error = settings(args(&["--backend", "cuda"]), default_file)
            .err()
            .unwrap();
        assert_eq!(error.to_string(), "--backend only applies with --mine");
    }

    #[test]
    fn the_proof_file_lives_next_to_the_node_key() {
        let home = Some(PathBuf::from("/home/node"));
        let key = PathBuf::from("/home/node/.mesh-llm/key");
        assert_eq!(node_key_path(None, home.clone()), Some(key.clone()));
        // An empty variable, as a service unit can set, counts as unset.
        assert_eq!(node_key_path(Some("".into()), home.clone()), Some(key));
        assert_eq!(
            node_key_path(Some("/srv/node-b.key".into()), home),
            Some(PathBuf::from("/srv/node-b.key"))
        );
        assert_eq!(node_key_path(None, None), None);
        assert_eq!(
            default_proof_file(std::path::Path::new("/home/node/.mesh-llm/key")),
            PathBuf::from("/home/node/.mesh-llm/key.proof-of-work.json")
        );
        // A second node on the machine has a key, and so a proof, of its own.
        assert_eq!(
            default_proof_file(std::path::Path::new("/srv/node-b.key")),
            PathBuf::from("/srv/node-b.key.proof-of-work.json")
        );
    }

    #[test]
    fn mining_saves_a_valid_proof_and_reuses_it_after_a_restart() {
        let file = std::env::temp_dir().join(format!("pow-proof-{}.json", uuid::Uuid::new_v4()));
        let last = miner::run(NODE, &mine_config(Some(file.clone())))
            .unwrap()
            .nonce;
        assert!(proof::check(NODE, json!({ "nonce": last }), BITS).is_ok());
        let again = miner::run(NODE, &mine_config(Some(file.clone()))).unwrap();
        assert_eq!(again, Proof { nonce: last });
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn a_saved_proof_with_too_little_work_is_mined_again() {
        let file = std::env::temp_dir().join(format!("pow-proof-{}.json", uuid::Uuid::new_v4()));
        let weak = miner::run(NODE, &mine_config(Some(file.clone()))).unwrap();
        let stronger = MineConfig {
            bits: BITS + 2.0,
            ..mine_config(Some(file.clone()))
        };
        let mined = miner::run(NODE, &stronger).unwrap();
        let shows = |proof: &Proof| proof::work_bits(&hash_for(NODE, proof.nonce));
        // Only an unlucky first proof already shows the stronger work.
        if shows(&weak) < BITS + 2.0 {
            assert_ne!(mined, weak);
        }
        assert!(shows(&mined) >= BITS + 2.0);
        // The new proof replaced the old one.
        assert_eq!(miner::run(NODE, &stronger).unwrap(), mined);
        std::fs::remove_file(file).unwrap();
    }

    fn finds_the_same_best_nonce_as_the_cpu(gpu: &dyn miner::Backend) {
        // The last start wraps past the largest nonce.
        let starts = [0u64, 0xffff_ff00, 1 << 40, u64::MAX - 100];
        for (case, start) in starts.into_iter().enumerate() {
            let midstate = proof::midstate(
                &proof::parse_node_id(if case == 1 { OTHER } else { NODE }).unwrap(),
            );
            let batch = gpu.search(&midstate, start).unwrap();
            let expected = (0..gpu.batch_size())
                .map(|i| start.wrapping_add(i))
                .map(|nonce| (proof::top(&proof::hash(&midstate, nonce)), nonce))
                .min()
                .unwrap();
            assert_eq!((batch.top, batch.nonce), expected, "start {start:#x}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal GPU, and a process sandbox may block Metal"]
    fn metal_finds_the_same_best_nonce_as_the_cpu() {
        finds_the_same_best_nonce_as_the_cpu(&metal::Metal::new(64).unwrap());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and its driver"]
    fn cuda_finds_the_same_best_nonce_as_the_cpu() {
        finds_the_same_best_nonce_as_the_cpu(&cuda::Cuda::new(4).unwrap());
    }
}
