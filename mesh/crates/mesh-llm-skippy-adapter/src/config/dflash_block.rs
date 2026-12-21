//! The block a DFlash draft was trained on, read from its GGUF header.
//!
//! The default draft cap depends on it: a draft trained on a short block
//! drafts the whole block (see
//! [`super::dflash_catalog::default_dflash_max_draft_tokens`]).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const BLOCK_SIZE_KEY: &str = "dflash.block_size";
/// Longest metadata key read; a longer one means the header is not GGUF
/// metadata this reader understands.
const MAX_KEY_BYTES: u64 = 1024;

/// Most of the file read while looking for the key. Metadata, tokenizer
/// included, sits well inside it; a header claiming more than this is not read
/// into the tensor data.
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// Deepest array nesting skipped: an array of arrays. A deeper one means the
/// header is not GGUF metadata this reader understands.
const MAX_ARRAY_DEPTH: u32 = 2;

const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;

/// The draft's trained block (`dflash.block_size`), in tokens. `None` when
/// the file cannot be read, is not a GGUF v2 or later, or does not say.
pub(super) fn scan_dflash_block_size(path: &Path) -> Option<u32> {
    let mut reader = BufReader::new(File::open(path).ok()?.take(MAX_HEADER_BYTES));
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || read_u32(&mut reader)? < 2 {
        return None;
    }
    let _tensors = read_u64(&mut reader)?;
    let entries = read_u64(&mut reader)?;
    for _ in 0..entries {
        let key_bytes = read_u64(&mut reader)?;
        if key_bytes > MAX_KEY_BYTES {
            return None;
        }
        let mut key = vec![0u8; usize::try_from(key_bytes).ok()?];
        reader.read_exact(&mut key).ok()?;
        let value_type = read_u32(&mut reader)?;
        if key == BLOCK_SIZE_KEY.as_bytes() {
            return match value_type {
                TYPE_UINT32 | TYPE_INT32 => read_u32(&mut reader),
                TYPE_UINT64 | TYPE_INT64 => u32::try_from(read_u64(&mut reader)?).ok(),
                _ => None,
            };
        }
        skip_value(&mut reader, value_type, 0)?;
    }
    None
}

/// Skips one value of `value_type`, nested `depth` arrays down. Stops at the
/// end of the file or of the bounded header, whatever count a header claims.
fn skip_value(reader: &mut impl Read, value_type: u32, depth: u32) -> Option<()> {
    match value_type {
        TYPE_STRING => {
            let bytes = read_u64(reader)?;
            skip_bytes(reader, bytes)
        }
        TYPE_ARRAY => {
            if depth >= MAX_ARRAY_DEPTH {
                return None;
            }
            let element_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            match scalar_bytes(element_type) {
                Some(width) => skip_bytes(reader, count.checked_mul(width)?),
                // Arrays of strings (the tokenizer) or of arrays.
                None => (0..count).try_for_each(|_| skip_value(reader, element_type, depth + 1)),
            }
        }
        scalar => skip_bytes(reader, scalar_bytes(scalar)?),
    }
}

/// Bytes a fixed-width GGUF value of `value_type` takes.
fn scalar_bytes(value_type: u32) -> Option<u64> {
    match value_type {
        // uint8, int8, bool
        0 | 1 | 7 => Some(1),
        // uint16, int16
        2 | 3 => Some(2),
        // uint32, int32, float32
        TYPE_UINT32 | TYPE_INT32 | 6 => Some(4),
        // uint64, int64, float64
        TYPE_UINT64 | TYPE_INT64 | 12 => Some(8),
        _ => None,
    }
}

fn skip_bytes(reader: &mut impl Read, bytes: u64) -> Option<()> {
    let skipped = std::io::copy(&mut reader.take(bytes), &mut std::io::sink()).ok()?;
    (skipped == bytes).then_some(())
}

fn read_u32(reader: &mut impl Read) -> Option<u32> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Option<u64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::super::test_support::{
        push_gguf_string, push_u32_kv, temp_dflash_draft_file as draft_file,
        temp_model_file_with_architecture,
    };
    use super::*;

    #[test]
    fn the_block_size_is_read_past_arrays() {
        assert_eq!(scan_dflash_block_size(draft_file(Some(8)).path()), Some(8));
        assert_eq!(
            scan_dflash_block_size(draft_file(Some(16)).path()),
            Some(16)
        );
    }

    #[test]
    fn a_header_without_a_block_size_reads_as_none() {
        assert_eq!(scan_dflash_block_size(draft_file(None).path()), None);
        let other = temp_model_file_with_architecture("dflash");
        assert_eq!(scan_dflash_block_size(other.path()), None);
        assert_eq!(
            scan_dflash_block_size(Path::new("/nonexistent/draft.gguf")),
            None
        );
        let mut truncated = tempfile::NamedTempFile::new().expect("temp draft");
        truncated.write_all(b"GGUF\x03\0\0\0").expect("write draft");
        truncated.flush().expect("flush draft");
        assert_eq!(scan_dflash_block_size(truncated.path()), None);
    }

    /// A header with one value (`push_value` writes its type and payload)
    /// ahead of `dflash.block_size` 8.
    fn header_with(push_value: impl FnOnce(&mut Vec<u8>)) -> tempfile::NamedTempFile {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        push_gguf_string(&mut bytes, "test.value");
        push_value(&mut bytes);
        push_u32_kv(&mut bytes, BLOCK_SIZE_KEY, 8);
        let mut file = tempfile::NamedTempFile::new().expect("temp draft");
        file.write_all(&bytes).expect("write draft");
        file.flush().expect("flush draft");
        file
    }

    /// An array nested `depth` arrays deep around a single uint32.
    fn push_nested_array(bytes: &mut Vec<u8>, depth: u32) {
        bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        for _ in 1..depth {
            bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
        }
        bytes.extend_from_slice(&TYPE_UINT32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
    }

    #[test]
    fn arrays_nest_at_most_two_deep() {
        let two = header_with(|bytes| push_nested_array(bytes, 2));
        assert_eq!(scan_dflash_block_size(two.path()), Some(8));
        let three = header_with(|bytes| push_nested_array(bytes, 3));
        assert_eq!(scan_dflash_block_size(three.path()), None);
        let deep = header_with(|bytes| push_nested_array(bytes, 100_000));
        assert_eq!(scan_dflash_block_size(deep.path()), None);
    }

    #[test]
    fn a_scalar_array_longer_than_the_header_bound_reads_as_none() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        push_gguf_string(&mut bytes, "test.payload");
        bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(MAX_HEADER_BYTES + 1).to_le_bytes());
        bytes.resize(
            bytes.len() + usize::try_from(MAX_HEADER_BYTES).unwrap() + 1,
            0,
        );
        push_u32_kv(&mut bytes, BLOCK_SIZE_KEY, 8);
        let mut file = tempfile::NamedTempFile::new().expect("temp draft");
        file.write_all(&bytes).expect("write draft");
        file.flush().expect("flush draft");
        assert_eq!(scan_dflash_block_size(file.path()), None);
    }

    #[test]
    fn a_huge_string_count_stops_at_the_end_of_the_file() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        push_gguf_string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&TYPE_STRING.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        push_gguf_string(&mut bytes, "<mask>");
        let mut file = tempfile::NamedTempFile::new().expect("temp draft");
        file.write_all(&bytes).expect("write draft");
        file.flush().expect("flush draft");
        assert_eq!(scan_dflash_block_size(file.path()), None);
    }
}
