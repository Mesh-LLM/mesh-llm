#[cfg(unix)]
use super::*;

// A service often runs without a home folder.
#[cfg(unix)]
#[test]
fn a_node_starts_with_a_home_that_is_not_a_folder() {
    if mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::a_node_starts_with_a_home_that_is_not_a_folder"
        ),
        "HOME",
        "/dev/null",
    ) {
        owner_runtime_config(&RuntimeOptions::default(), &plugin::MeshConfig::default()).unwrap();
    }
}

// HOME redirects the default trust store only on Unix.
#[cfg(unix)]
#[test]
fn an_ordinary_node_keeps_reading_the_default_trust_store() {
    let home = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::an_ordinary_node_keeps_reading_the_default_trust_store"
        ),
        "HOME",
        home.path().to_str().unwrap(),
    ) {
        return;
    }
    let options = RuntimeOptions {
        trust_owner: vec!["from-flag".into()],
        ..Default::default()
    };
    let source = owner_runtime_config(&options, &plugin::MeshConfig::default())
        .unwrap()
        .trust_store_source
        .expect("the store is read again while the node runs");
    assert_eq!(
        source.path,
        crate::crypto::default_trust_store_path().unwrap()
    );
    assert_eq!(source.extra_owners, ["from-flag"]);
}
