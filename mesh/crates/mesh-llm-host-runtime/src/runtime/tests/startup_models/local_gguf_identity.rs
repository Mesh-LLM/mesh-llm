use super::*;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// Stand in for Hugging Face: answer every request with 404 and count it, until dropped.
struct RefusingHub {
    address: std::net::SocketAddr,
    requests: Arc<AtomicUsize>,
    stopped: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl RefusingHub {
    fn start() -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind hub stand-in");
        let address = listener.local_addr().expect("hub address");
        let requests = Arc::new(AtomicUsize::new(0));
        let stopped = Arc::new(AtomicBool::new(false));
        let (counter, stop) = (Arc::clone(&requests), Arc::clone(&stopped));
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                counter.fetch_add(1, Ordering::SeqCst);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.read(&mut [0_u8; 8192]);
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        });
        Self {
            address,
            requests,
            stopped,
            thread: Some(thread),
        }
    }
}

impl Drop for RefusingHub {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        // The thread waits for a connection, so it ends with the next one.
        if std::net::TcpStream::connect(self.address).is_ok()
            && let Some(thread) = self.thread.take()
        {
            let _ = thread.join();
        }
    }
}

/// A private hub folder, digest cache and home, and a stand-in for Hugging Face.
struct LocalGgufFixture {
    _catalog: models::remote_catalog::CatalogEntriesOverrideGuard,
    _env: Vec<EnvVarGuard>,
    hub: PathBuf,
    server: RefusingHub,
    _dir: tempfile::TempDir,
}

impl LocalGgufFixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        // Model names hash the path, so it must not change when a load resolves symlinks.
        let root = dir.path().canonicalize().expect("canonical tempdir");
        let hub = root.join("hub");
        std::fs::create_dir(&hub).expect("create hub");
        let server = RefusingHub::start();
        let hub_url = format!("http://{}", server.address);
        Self {
            _catalog: models::remote_catalog::set_catalog_entries_for_test(Vec::new()),
            _env: vec![
                EnvVarGuard::set_path("HF_HUB_CACHE", &hub),
                EnvVarGuard::set_path("HF_ENDPOINT", Path::new(&hub_url)),
                EnvVarGuard::set_path("MESH_LLM_HASH_CACHE_DIR", &root.join("hashes")),
                EnvVarGuard::set_path("HOME", &root.join("home")),
                EnvVarGuard::remove("XDG_CACHE_HOME"),
            ],
            hub,
            server,
            _dir: dir,
        }
    }

    fn gguf(&self, name: &str, context_length: u32) -> PathBuf {
        let path = self.hub.join(name);
        write_identity_test_gguf(&path, context_length);
        path
    }

    /// A GGUF large enough for the inventory, which skips files under 500 MB.
    fn listed_gguf(&self, name: &str, context_length: u32) -> PathBuf {
        let path = self.gguf(name, context_length);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(500_000_001))
            .expect("grow sparse GGUF");
        path
    }
}

/// A node that has made the first scan of its start.
async fn scanned_node() -> mesh::Node {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
        .await
        .expect("node");
    node.set_available_models(models::scan_local_models()).await;
    node
}

/// Start `node` with `spec` in the order a real start does, up to the point where
/// its model serves. Return the served name and the listing.
async fn serve(
    node: &mesh::Node,
    spec: StartupModelSpec,
) -> (String, crate::network::nostr::MeshListing) {
    let plan = startup_plan(spec).await;
    let served = plan.declared_ref.clone();
    crate::runtime::run_auto::advertise_run_auto_models(node, &[plan], &served, String::new())
        .await;
    node.set_hosted_models(vec![served.clone()]).await;
    let listing = crate::network::discovery::build_local_mesh_listing(node, None, None, None).await;
    (served, listing)
}

async fn startup_plan(spec: StartupModelSpec) -> StartupModelPlan {
    tokio::time::timeout(
        Duration::from_secs(120),
        resolve_startup_models(&[spec], false),
    )
    .await
    .expect("a local GGUF resolves in time")
    .expect("resolve local GGUF")
    .remove(0)
}

#[tokio::test]
#[serial_test::serial]
async fn a_served_local_gguf_is_listed_once() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.listed_gguf("Listed-Once-Q4_K_M.gguf", 4096);
    let node = scanned_node().await;
    let path_name = models::model_ref_for_path(&path);
    assert_eq!(node.available_models().await, [path_name]);

    let (served, listing) = serve(&node, direct_gguf_startup_spec(&path, None)).await;
    assert_eq!(listing.serving, std::slice::from_ref(&served));
    assert_eq!(listing.on_disk, Vec::<String>::new());

    assert_eq!(models::scan_local_models(), std::slice::from_ref(&served));
    let inventory = models::scan_local_inventory_snapshot_with_progress(|_| {});
    assert_eq!(
        inventory.model_names,
        std::collections::HashSet::from([served.clone()])
    );
    assert_eq!(inventory.size_by_name.get(&served), Some(&500_000_001));
    assert_eq!(
        inventory
            .display_name_by_name
            .get(&served)
            .map(String::as_str),
        Some("Listed-Once-Q4_K_M")
    );
    assert_eq!(inventory.metadata_by_name[&served].context_length, 4096);
}

/// An earlier run hashed the file, so the first scan lists its content name.
#[tokio::test]
#[serial_test::serial]
async fn a_config_entry_by_path_name_is_listed_once_after_a_restart() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.listed_gguf("restarted.gguf", 5006);
    let content_name = load(&path);
    let node = scanned_node().await;
    assert_eq!(node.available_models().await, [content_name]);

    let path_name = models::model_ref_for_path(&path);
    let mut spec = direct_gguf_startup_spec(Path::new(&path_name), None);
    spec.config_model_id = Some(path_name.clone());
    let (served, listing) = serve(&node, spec).await;
    assert_eq!(served, path_name);
    assert_eq!(listing.serving, [path_name]);
    assert_eq!(listing.on_disk, Vec::<String>::new());
}

/// The content name is the file's SHA-256, so anyone who reads a listing could
/// tell which file it is.
#[tokio::test]
#[serial_test::serial]
async fn a_listing_never_names_an_unserved_local_gguf_by_its_content() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.listed_gguf("private.gguf", 5008);
    let path_name = models::model_ref_for_path(&path);
    let on_disk = async |node: &mesh::Node| {
        crate::network::discovery::build_local_mesh_listing(node, None, None, None)
            .await
            .on_disk
    };
    assert_eq!(on_disk(&scanned_node().await).await, [path_name]);

    let content_name = load(&path);
    let node = scanned_node().await;
    assert_eq!(node.available_models().await, [content_name]);
    assert_eq!(on_disk(&node).await, Vec::<String>::new());

    let mut spec = direct_gguf_startup_spec(&path, None);
    spec.config_model_id = Some("my-model".to_string());
    let (served, listing) = serve(&node, spec).await;
    assert_eq!(listing.serving, [served]);
    assert_eq!(listing.on_disk, Vec::<String>::new());
}

/// A cold model has to load by the name it is listed under, also after a restart.
#[tokio::test]
#[serial_test::serial]
async fn an_on_demand_local_gguf_is_listed_by_a_name_that_loads_it() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.listed_gguf("on-demand.gguf", 5007);
    let content_name = load(&path);
    let path_name = models::model_ref_for_path(&path);

    for (configured, listed) in [(content_name.as_str(), &content_name), ("cold", &path_name)] {
        let config: plugin::MeshConfig = toml::from_str(&format!(
            "[[models]]\nmodel = '{configured}'\nlifecycle.load = 'on_demand'\n\
             hardware.model_path = '{}'",
            path.display()
        ))
        .expect("on-demand config");
        let node = scanned_node().await;
        let (intents, _intent_rx) = tokio::sync::mpsc::channel(1);
        *node.model_intent_tx.lock().await = Some(intents);
        let (_targets, targets) = tokio::sync::watch::channel(Default::default());
        crate::runtime::native_model_lifecycle::install(&node, &config, targets)
            .await
            .expect("install on-demand models");

        assert_eq!(node.available_models().await, std::slice::from_ref(listed));
        let lifecycle = node.native_model_lifecycle.get().expect("lifecycle");
        assert!(lifecycle.manages(listed), "{listed} must load the model");
    }
}

/// The name a listing shows for `path`, as a scan of its folder finds it.
fn listed(path: &Path) -> String {
    models::local::listed_model_ref(models::model_ref_for_path(path))
}

fn load(path: &Path) -> String {
    let package = crate::inference::skippy::synthetic_direct_gguf_package("test", path)
        .expect("index local GGUF");
    format!("local-gguf/sha256-{}", package.source_model_sha256)
}

/// What a load before a restart leaves behind: the recorded digest of `path`, in a process
/// that never hashed it. Return its content name.
fn hashed_before_restart(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    use skippy_api::hash_cache::{file_ctime_nanos, file_mtime_nanos};

    let metadata = path.metadata().expect("stat GGUF");
    let digest = hex::encode(Sha256::digest(std::fs::read(path).expect("read GGUF")));
    mesh_llm_skippy_adapter::hash_cache::open_default()
        .expect("digest cache")
        .store(
            path,
            metadata.len(),
            file_mtime_nanos(&metadata).expect("modification time"),
            file_ctime_nanos(&metadata),
            &digest,
        );
    format!("local-gguf/sha256-{digest}")
}

#[test]
#[serial_test::serial]
fn a_listed_name_follows_the_content_a_load_has_hashed() {
    let fixture = LocalGgufFixture::new();
    let first = fixture.gguf("first.gguf", 5001);
    let copy = fixture.gguf("copy.gguf", 5001);
    let unhashed = listed(&copy);

    let content = load(&first);
    assert_eq!(listed(&first), content);
    assert_eq!(listed(&copy), unhashed, "a listing must not hash a file");
    assert_ne!(unhashed, content);
    assert_eq!(load(&copy), content);
    assert_eq!(listed(&copy), content, "copies share one name");

    let before = std::fs::metadata(&copy).expect("stat copy");
    write_identity_test_gguf(&copy, 5002);
    let file = std::fs::File::options()
        .write(true)
        .open(&copy)
        .expect("open copy");
    file.set_modified(before.modified().expect("mtime") + Duration::from_secs(10))
        .expect("move mtime");
    assert_eq!(file.metadata().expect("stat copy").len(), before.len());
    assert_ne!(listed(&copy), content, "changed bytes lose the old name");
    assert_eq!(models::find_model_path(&content), first);
    let changed = load(&copy);
    assert_ne!(changed, content);
    assert_eq!(listed(&copy), changed);
}

/// Copy tools can restore the modification time, but not the time of the change itself.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_file_replaced_with_its_old_size_and_time_loses_its_content_name() {
    use std::os::unix::fs::MetadataExt;

    let fixture = LocalGgufFixture::new();
    let path = fixture.gguf("replaced.gguf", 5009);
    let content = load(&path);
    assert_eq!(listed(&path), content);
    let stat = || std::fs::metadata(&path).expect("stat GGUF");
    let change_time = |file: &std::fs::Metadata| (file.ctime(), file.ctime_nsec());
    let before = stat();

    // Some file systems count time in steps of a few milliseconds.
    while change_time(&stat()) == change_time(&before) {
        write_identity_test_gguf(&path, 5010);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_modified(before.modified()?))
            .expect("restore mtime");
    }
    let after = stat();
    assert_eq!(after.len(), before.len());
    assert_eq!(after.modified().unwrap(), before.modified().unwrap());

    assert_ne!(listed(&path), content);
    assert_ne!(models::find_model_path(&content), path);
    assert_ne!(load(&path), content, "a load hashes the new bytes");
}

/// Put other content of another size at `path`.
fn replace(path: &Path, context_length: u32) {
    write_identity_test_gguf(path, context_length);
    std::fs::File::options()
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(b"\0"))
        .expect("grow the new GGUF");
}

/// The file that a load by `name` opens.
async fn opened(name: &str) -> anyhow::Result<PathBuf> {
    models::resolve_model_spec(Path::new(name)).await
}

#[tokio::test]
#[serial_test::serial]
async fn a_content_name_never_opens_the_file_that_replaced_the_served_one() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.gguf("served.gguf", 5012);
    let content = startup_plan(direct_gguf_startup_spec(&path, None))
        .await
        .declared_ref;
    assert_eq!(models::find_model_path(&content), path);
    assert_eq!(opened(&content).await.unwrap(), path);

    replace(&path, 5013);
    let error = opened(&content)
        .await
        .expect_err("no file has this content");
    assert!(
        error.to_string().contains("Load the file by its path"),
        "{error:#}"
    );
    assert_eq!(
        fixture.server.requests.load(Ordering::SeqCst),
        0,
        "a hash of a local file must not be sent to Hugging Face"
    );
    assert!(!models::find_model_path(&content).exists());

    let copy = fixture.gguf("copy.gguf", 5012);
    assert_eq!(load(&copy), content);
    assert_eq!(models::find_model_path(&content), copy);
    assert_eq!(opened(&content).await.unwrap(), copy);
}

/// A config entry can give any name to a file, for example after the file was updated. The
/// name still describes that file, but only a file with the named content may be opened.
#[tokio::test]
#[serial_test::serial]
async fn a_content_name_never_opens_another_file_that_a_config_entry_gives_it_to() {
    let fixture = LocalGgufFixture::new();
    let original = fixture.gguf("original.gguf", 5017);
    let content = hashed_before_restart(&original);
    let single = fixture.gguf("other.gguf", 5018);
    let shards = ["other-00001-of-00002.gguf", "other-00002-of-00002.gguf"]
        .map(|name| fixture.gguf(name, 5019));

    for other in [&single, &shards[0]] {
        let mut spec = direct_gguf_startup_spec(other, Some(&content));
        spec.config_model_id = Some(content.clone());
        let plan = startup_plan(spec).await;
        assert_eq!(plan.declared_ref, content);
        assert_eq!(&plan.resolved_path, other);

        assert_eq!(models::find_model_path(&content), original);
        assert_eq!(opened(&content).await.unwrap(), original);
        assert_eq!(&models::served_model_path(&content), other);
        assert!(models::served_model_metadata_for_model(&content).is_some());
    }

    std::fs::remove_file(&original).expect("remove original");
    assert!(!models::find_model_path(&content).exists());
    assert!(opened(&content).await.is_err());
}

/// A config entry gives the name to one file, and a runtime load by it opens another.
#[tokio::test]
#[serial_test::serial]
async fn a_load_by_content_name_takes_the_projector_beside_the_file_it_opens() {
    let fixture = LocalGgufFixture::new();
    let original = fixture.gguf("original.gguf", 5023);
    let content = hashed_before_restart(&original);
    let other = fixture.gguf("other.gguf", 5024);
    let projector = |model: &Path| {
        let name = model.file_name().unwrap().to_str().unwrap();
        model.with_file_name(format!("mmproj-{name}"))
    };
    for model in [&original, &other] {
        std::fs::write(projector(model), b"GGUF").expect("write projector");
    }

    let configured = startup_plan(direct_gguf_startup_spec(&other, Some(&content))).await;
    let loaded = [configured.resolved_path, opened(&content).await.unwrap()];
    assert_eq!(loaded, [other, original]);
    for model in &loaded {
        assert_eq!(
            crate::runtime::local::mmproj_path_for_model(&content, model),
            Some(projector(model))
        );
    }
}

/// The loaded path is a blob without a file name, so only the model's name leads to the
/// snapshot that holds the projector.
#[cfg(unix)]
#[tokio::test]
#[serial_test::serial]
async fn a_cached_hugging_face_model_finds_the_projector_in_its_snapshot() {
    let fixture = LocalGgufFixture::new();
    let revision = "c".repeat(40);
    let repo = fixture.hub.join("models--mesh-test--vision");
    let snapshot = repo.join("snapshots").join(&revision);
    let blob = repo.join("blobs").join("d".repeat(64));
    for dir in [&snapshot, &repo.join("blobs"), &repo.join("refs")] {
        std::fs::create_dir_all(dir).expect("create cache folder");
    }
    write_identity_test_gguf(&blob, 5025);
    std::fs::write(repo.join("refs/main"), &revision).expect("write ref");
    std::os::unix::fs::symlink(&blob, snapshot.join("vision-Q8_0.gguf")).expect("link blob");
    let projector = snapshot.join("mmproj-F16.gguf");
    std::fs::write(&projector, b"GGUF").expect("write projector");

    let name = format!("mesh-test/vision@{revision}:Q8_0");
    let loaded = opened(&name).await.unwrap();
    assert_eq!(loaded, blob);
    assert_eq!(
        crate::runtime::local::mmproj_path_for_model(&name, &loaded),
        Some(projector)
    );
}

/// A runtime load registers its file only when it's done.
#[test]
#[serial_test::serial]
fn a_file_replaced_during_its_load_is_not_found_by_its_old_content_name() {
    let fixture = LocalGgufFixture::new();
    let single = fixture.gguf("loading.gguf", 5020);
    let shards = ["loading-00001-of-00002.gguf", "loading-00002-of-00002.gguf"]
        .map(|name| fixture.gguf(name, 5021));

    for (path, replaced) in [(&single, &single), (&shards[0], &shards[1])] {
        let content = load(path);
        assert_eq!(&models::find_model_path(&content), path);
        replace(replaced, 5022);
        models::remember_served_model_ref(&content, path);
        assert!(!models::find_model_path(&content).exists());
    }
}

/// No digest is recorded for a set, so only the process that hashed it finds it.
#[tokio::test]
#[serial_test::serial]
async fn a_served_sharded_set_is_found_by_its_content_name_until_a_shard_changes() {
    let fixture = LocalGgufFixture::new();
    let shards = ["served-00001-of-00002.gguf", "served-00002-of-00002.gguf"]
        .map(|name| fixture.gguf(name, 5014));
    let content = startup_plan(direct_gguf_startup_spec(&shards[0], None))
        .await
        .declared_ref;
    assert_eq!(models::find_model_path(&content), shards[0]);
    assert_eq!(opened(&content).await.unwrap(), shards[0]);

    replace(&shards[1], 5015);
    assert!(!models::find_model_path(&content).exists());
    assert!(opened(&content).await.is_err());
}

/// Names are looked up in the model cache only, so they don't find a file elsewhere
/// after a restart, although its digest is still recorded.
#[tokio::test]
#[serial_test::serial]
async fn a_file_outside_the_model_cache_needs_its_path_after_a_restart() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.hub.with_file_name("elsewhere.gguf");
    write_identity_test_gguf(&path, 5016);
    let content = hashed_before_restart(&path);
    assert_eq!(listed(&path), content, "the digest is recorded");
    let path_name = models::model_ref_for_path(&path);
    // This process has seen the path name, which a restart forgets.
    models::remember_served_model_ref(&path_name, Path::new("not-seen-yet.gguf"));

    for name in [&content, &path_name] {
        assert!(!models::find_model_path(name).exists(), "{name}");
    }
    let error = opened(&content).await.expect_err("not in the model cache");
    assert!(
        error.to_string().contains("Load the file by its path"),
        "{error:#}"
    );

    let plan = startup_plan(direct_gguf_startup_spec(&path, None)).await;
    assert_eq!(plan.declared_ref, content);
    assert_eq!(opened(&content).await.unwrap(), path);
}

#[test]
#[serial_test::serial]
fn a_sharded_set_keeps_its_listed_names() {
    let fixture = LocalGgufFixture::new();
    let shards = ["set-00001-of-00002.gguf", "set-00002-of-00002.gguf"];
    let scanned = shards.map(|name| models::model_ref_for_path(&fixture.gguf(name, 5003)));

    load(&fixture.hub.join(shards[0]));
    assert_eq!(
        scanned.clone().map(models::local::listed_model_ref),
        scanned,
        "only the set as a whole has a content name"
    );
}

/// Config files and API clients hold both names, so each must load the file and
/// be the name it is then served and listed under.
#[tokio::test]
#[serial_test::serial]
async fn both_names_of_a_local_gguf_load_and_are_served_as_requested() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.gguf("two-names.gguf", 5004);
    let path_name = models::model_ref_for_path(&path);
    let content_name = hashed_before_restart(&path);

    for requested in [&content_name, &path_name] {
        let on_command_line = direct_gguf_startup_spec(Path::new(requested), None);
        let mut in_config = direct_gguf_startup_spec(Path::new(requested), None);
        in_config.config_model_id = Some(requested.clone());
        for spec in [on_command_line, in_config] {
            let plan = startup_plan(spec).await;
            assert_eq!(plan.resolved_path, path);
            assert_eq!(&plan.declared_ref, requested);
        }
        assert_eq!(&listed(&path), requested);
    }
    assert_eq!(
        fixture.server.requests.load(Ordering::SeqCst),
        0,
        "a local file's name must not be looked up on Hugging Face"
    );
}

#[test]
#[serial_test::serial]
fn a_repository_of_an_owner_called_local_gguf_can_be_a_layer_package() {
    let _fixture = LocalGgufFixture::new();
    let _probe = models::remote_catalog::set_hf_model_file_probe_for_test(|_, _, _| true);
    let package = |name: &str| resolve_split_layer_package(name, Path::new(name));

    assert_eq!(
        package("local-gguf/custom-package").as_deref(),
        Some("hf://local-gguf/custom-package")
    );
    // As long as a digest, but no digest.
    let repository = format!("local-gguf/sha256-{}", "g".repeat(64));
    assert_eq!(package(&repository), Some(format!("hf://{repository}")));
    for digits in [16, 64] {
        let generated = format!("local-gguf/sha256-{}", "a".repeat(digits));
        assert_eq!(package(&generated), None, "{generated}");
    }
}

/// The listing shows one name, and a query may use the other.
#[tokio::test]
#[serial_test::serial]
async fn split_readiness_finds_a_local_gguf_by_both_names() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.listed_gguf("split.gguf", 5011);
    let path_name = models::model_ref_for_path(&path);
    let content_name = load(&path);
    let mut node = scanned_node().await;
    node.vram_bytes = 8_000_000_000;
    let api = crate::runtime::tests::build_test_mesh_api_for(node).await;

    for name in [&content_name, &path_name] {
        let report = api.split_readiness_report(name).await;
        assert_eq!(report.participant_count, 1, "{name}: {report:?}");
        assert_eq!(report.participants[0].model_source_state, "available");
    }
    let other = api.split_readiness_report("local-gguf/other").await;
    assert_eq!(other.participant_count, 0);
}

/// A node that has the file on disk must not rename it when a peer serves it.
#[test]
#[serial_test::serial]
fn a_content_name_is_its_own_public_id() {
    let fixture = LocalGgufFixture::new();
    let content_name = load(&fixture.gguf("peer-serves-this.gguf", 5005));

    assert!(models::find_model_path(&content_name).is_file());
    assert_eq!(
        crate::network::openai::model_names::public_model_id(&content_name, None, ""),
        content_name
    );
}

/// The name of the entry a configured load of `requested` continues under.
fn entry_for(entries: &[&String], requested: &str) -> Option<String> {
    let config = plugin::MeshConfig {
        models: entries
            .iter()
            .map(|model| ModelConfigEntry {
                model: model.to_string(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    normalize_runtime_model_request_for_config(
        &config,
        Some(requested.to_string()),
        requested.to_string(),
        String::new(),
    )
    .ok()
    .and_then(|(_, entry, _)| entry)
}

/// A restart forgets which file a name was seen for.
fn restart(names: [&String; 2]) {
    for name in names {
        models::remember_served_model_ref(name, Path::new("not-seen-yet.gguf"));
    }
}

/// A config written before the first load holds the path name, while a listing
/// shows the content name from then on.
#[test]
#[serial_test::serial]
fn either_name_of_a_local_gguf_finds_the_config_entry_under_the_other() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.gguf("configured.gguf", 5006);
    let path_name = models::model_ref_for_path(&path);
    let content_name = load(&path);

    for (entry, requested) in [(&path_name, &content_name), (&content_name, &path_name)] {
        restart([&path_name, &content_name]);
        assert_eq!(entry_for(&[entry], requested).as_ref(), Some(entry));
    }
}

/// No scan finds a file outside the model cache, so only the load itself can tell
/// that a config entry is for it.
#[test]
#[serial_test::serial]
fn the_path_of_a_local_gguf_finds_the_config_entry_under_either_name() {
    let fixture = LocalGgufFixture::new();
    let path = fixture.hub.with_file_name("elsewhere.gguf");
    write_identity_test_gguf(&path, 5008);
    let path_name = models::model_ref_for_path(&path);
    let requested = path.display().to_string();
    assert_eq!(
        entry_for(&[&path_name], &requested),
        Some(path_name.clone())
    );

    let content_name = load(&path);
    for entry in [&path_name, &content_name] {
        restart([&path_name, &content_name]);
        assert_eq!(entry_for(&[entry], &requested).as_ref(), Some(entry));
    }
}

/// Copies share a content name, and a load of it opens one of them. Only the
/// entry of that copy may supply the settings.
#[tokio::test]
#[serial_test::serial]
async fn a_shared_content_name_finds_the_entry_of_the_copy_it_opens() {
    let fixture = LocalGgufFixture::new();
    let copies = ["a.gguf", "b.gguf"].map(|name| fixture.gguf(name, 5007));
    let content_names = copies.each_ref().map(|path| load(path));
    assert_eq!(content_names[0], content_names[1]);

    for served in [None, Some(&copies[0]), Some(&copies[1])] {
        if let Some(path) = served {
            models::remember_served_model_ref(&content_names[0], path);
        }
        let opened = models::resolve_model_spec(Path::new(&content_names[0]))
            .await
            .expect("resolve the content name");
        for path in &copies {
            let entry = models::model_ref_for_path(path);
            let expected = (*path == opened).then(|| entry.clone());
            assert_eq!(
                entry_for(&[&entry], &content_names[0]),
                expected,
                "served {served:?}, opened {opened:?}, entry of {path:?}"
            );
        }
    }
}
