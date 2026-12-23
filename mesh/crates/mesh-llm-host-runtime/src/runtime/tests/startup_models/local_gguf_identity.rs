use super::*;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Stand in for Hugging Face: answer every request with 404 and count it.
fn refusing_hub() -> (String, Arc<AtomicUsize>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind hub stand-in");
    let url = format!("http://{}", listener.local_addr().expect("hub address"));
    let requests = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&requests);
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            counter.fetch_add(1, Ordering::SeqCst);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.read(&mut [0_u8; 8192]);
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    });
    (url, requests)
}

/// A private hub folder, digest cache and home, and a stand-in for Hugging Face.
struct LocalGgufFixture {
    _catalog: models::remote_catalog::CatalogEntriesOverrideGuard,
    _env: Vec<EnvVarGuard>,
    hub: PathBuf,
    hub_requests: Arc<AtomicUsize>,
    _dir: tempfile::TempDir,
}

impl LocalGgufFixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        // Model names hash the path, so it must not change when a load resolves symlinks.
        let root = dir.path().canonicalize().expect("canonical tempdir");
        let hub = root.join("hub");
        std::fs::create_dir(&hub).expect("create hub");
        let (hub_url, hub_requests) = refusing_hub();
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
            hub_requests,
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
    let content_name = load(&path);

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
        fixture.hub_requests.load(Ordering::SeqCst),
        0,
        "a local file's name must not be looked up on Hugging Face"
    );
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
