pub use skippy_model_artifact::gguf::{
    GgufCompactMeta, GgufKvCacheQuant, GgufKvCacheType, scan_gguf_bundle_total_parameters,
    scan_gguf_compact_meta, scan_gguf_vocab_token_count,
};

use std::io::{BufReader, Read, Seek};
use std::path::Path;

const CHAT_TEMPLATE_KEY: &[u8] = b"tokenizer.chat_template";
/// Shipped templates are a few KB to a few tens of KB.
const MAX_CHAT_TEMPLATE_BYTES: u64 = 1 << 20;
const MAX_METADATA_KEY_BYTES: u64 = 1 << 16;
const MAX_METADATA_KV_COUNT: u64 = 1 << 20;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

/// Provenance strings carried in a GGUF header (excluding license strings,
/// which never establish domain expertise on their own).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GgufIdentityHints {
    pub general_name: Option<String>,
    pub general_basename: Option<String>,
    pub base_model_name: Option<String>,
    pub base_model_repo_url: Option<String>,
}

impl GgufIdentityHints {
    pub fn is_empty(&self) -> bool {
        self.general_name.is_none()
            && self.general_basename.is_none()
            && self.base_model_name.is_none()
            && self.base_model_repo_url.is_none()
    }
}

/// Scan lightweight `general.*` identity fields from a GGUF header, skipping
/// vocabulary and tensor arrays.
pub fn scan_gguf_identity_hints(path: &Path) -> Option<GgufIdentityHints> {
    let file = std::fs::File::open(path).ok()?;
    read_gguf_identity_hints(&mut BufReader::new(file))
}

/// The chat template a GGUF carries in `tokenizer.chat_template`, or `None`
/// when the file has none or its metadata cannot be read. Only the metadata
/// is read: values before the template, the vocabulary included, are skipped.
pub fn scan_gguf_chat_template(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    read_gguf_chat_template(&mut BufReader::new(file))
}

fn read_gguf_identity_hints<R: Read + Seek>(reader: &mut R) -> Option<GgufIdentityHints> {
    const MAX_IDENTITY_VALUE_BYTES: u64 = 4096;
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || !(2..=3).contains(&read_u32(reader)?) {
        return None;
    }
    let _tensor_count = read_u64(reader)?;
    let kv_count = read_u64(reader)?;
    if kv_count > MAX_METADATA_KV_COUNT {
        return None;
    }
    let mut hints = GgufIdentityHints::default();
    let mut remaining = 4u8;
    for _ in 0..kv_count {
        let key = read_bytes(reader, MAX_METADATA_KEY_BYTES)?;
        let value_type = read_u32(reader)?;
        let target = match key.as_slice() {
            b"general.name" => Some(&mut hints.general_name),
            b"general.basename" => Some(&mut hints.general_basename),
            b"general.base_model.0.name" => Some(&mut hints.base_model_name),
            b"general.base_model.0.repo_url" => Some(&mut hints.base_model_repo_url),
            _ => None,
        };
        if let Some(slot) = target
            && value_type == GGUF_TYPE_STRING
        {
            if let Ok(text) = String::from_utf8(read_bytes(reader, MAX_IDENTITY_VALUE_BYTES)?) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    *slot = Some(trimmed.to_string());
                }
            }
            remaining = remaining.saturating_sub(1);
            if remaining == 0 {
                break;
            }
            continue;
        }
        skip_value(reader, value_type)?;
    }
    (!hints.is_empty()).then_some(hints)
}

fn read_gguf_chat_template<R: Read + Seek>(reader: &mut R) -> Option<String> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || !(2..=3).contains(&read_u32(reader)?) {
        return None;
    }
    let _tensor_count = read_u64(reader)?;
    let kv_count = read_u64(reader)?;
    if kv_count > MAX_METADATA_KV_COUNT {
        return None;
    }
    for _ in 0..kv_count {
        let key = read_bytes(reader, MAX_METADATA_KEY_BYTES)?;
        let value_type = read_u32(reader)?;
        if key == CHAT_TEMPLATE_KEY && value_type == GGUF_TYPE_STRING {
            return String::from_utf8(read_bytes(reader, MAX_CHAT_TEMPLATE_BYTES)?).ok();
        }
        skip_value(reader, value_type)?;
    }
    None
}

fn skip_value<R: Read + Seek>(reader: &mut R, value_type: u32) -> Option<()> {
    match value_type {
        GGUF_TYPE_STRING => {
            let len = read_u64(reader)?;
            skip_bytes(reader, len)
        }
        GGUF_TYPE_ARRAY => {
            let element_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if element_type == GGUF_TYPE_STRING {
                // Each element reads its length first, so a forged count
                // stops at the end of the file.
                for _ in 0..count {
                    skip_value(reader, GGUF_TYPE_STRING)?;
                }
                return Some(());
            }
            skip_bytes(reader, count.checked_mul(fixed_value_size(element_type)?)?)
        }
        _ => skip_bytes(reader, fixed_value_size(value_type)?),
    }
}

/// Byte size of a fixed-width GGUF value type; `None` for strings, arrays
/// and unknown types.
fn fixed_value_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_bytes<R: Seek>(reader: &mut R, len: u64) -> Option<()> {
    reader.seek_relative(i64::try_from(len).ok()?).ok()
}

fn read_bytes<R: Read>(reader: &mut R, max: u64) -> Option<Vec<u8>> {
    let len = read_u64(reader)?;
    if len > max {
        return None;
    }
    let mut bytes = vec![0u8; usize::try_from(len).ok()?];
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn read_u32<R: Read>(reader: &mut R) -> Option<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> Option<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::read_gguf_chat_template;
    use std::io::Cursor;

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    /// A metadata-only GGUF laid out like llama.cpp writes one: scalar keys,
    /// the vocabulary as a string array, a numeric array, then the template.
    fn gguf_with_template(template: Option<&str>) -> Vec<u8> {
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(3 + u64::from(template.is_some())).to_le_bytes());
        push_string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        push_string(&mut bytes, "qwen3");
        push_string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        for token in ["<think>", "hello", "<|im_end|>"] {
            push_string(&mut bytes, token);
        }
        push_string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        for kind in [3i32, 1, 3] {
            bytes.extend_from_slice(&kind.to_le_bytes());
        }
        if let Some(template) = template {
            push_string(&mut bytes, "tokenizer.chat_template");
            bytes.extend_from_slice(&8u32.to_le_bytes());
            push_string(&mut bytes, template);
        }
        bytes
    }

    #[test]
    fn reads_the_template_after_the_vocabulary() {
        let template = "{{- '<|im_start|>assistant\\n' }}";
        let bytes = gguf_with_template(Some(template));
        assert_eq!(
            read_gguf_chat_template(&mut Cursor::new(bytes)).as_deref(),
            Some(template)
        );
    }

    #[test]
    fn a_gguf_without_a_template_has_none() {
        let bytes = gguf_with_template(None);
        assert_eq!(read_gguf_chat_template(&mut Cursor::new(bytes)), None);
    }

    #[test]
    fn truncated_or_foreign_files_have_no_template() {
        let mut bytes = gguf_with_template(Some("{{ messages }}"));
        bytes.truncate(bytes.len() - 4);
        assert_eq!(read_gguf_chat_template(&mut Cursor::new(bytes)), None);
        assert_eq!(
            read_gguf_chat_template(&mut Cursor::new(b"{\"chat_template\":1}".to_vec())),
            None
        );
    }

    #[test]
    fn a_forged_vocabulary_count_stops_at_the_end_of_the_file() {
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        push_string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(read_gguf_chat_template(&mut Cursor::new(bytes)), None);
    }
}
