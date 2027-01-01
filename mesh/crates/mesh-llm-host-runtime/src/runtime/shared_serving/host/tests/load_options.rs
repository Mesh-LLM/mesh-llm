use super::*;

/// Write a GGUF header without tensors. `mtp_layers` is its number of MTP layers.
fn write_gguf(path: &std::path::Path, mtp_layers: u32) {
    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    let numbers = [
        ("qwen35.block_count", 4u32),
        ("qwen35.nextn_predict_layers", mtp_layers),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&(numbers.len() as u64 + 1).to_le_bytes());
    text(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    text(&mut bytes, "qwen35");
    for (key, value) in numbers {
        text(&mut bytes, key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test]
/// Native MTP keeps concurrent requests out of decode batches, so only a model
/// with MTP heads may switch it on.
async fn native_mtp_follows_the_model() {
    let fixture = Fixture::detached().await;
    let config = &fixture.host.config;

    write_gguf(&config.model_path, 0);
    assert!(!super::super::load_options(config).native_mtp_enabled);

    write_gguf(&config.model_path, 1);
    assert!(super::super::load_options(config).native_mtp_enabled);
    fixture.close().await;
}
