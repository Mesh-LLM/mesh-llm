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

const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;

/// The draft's trained block (`dflash.block_size`), in tokens. `None` when
/// the file cannot be read, is not a GGUF v2 or later, or does not say.
pub(super) fn scan_dflash_block_size(path: &Path) -> Option<u32> {
    let mut reader = BufReader::new(File::open(path).ok()?);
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
        skip_value(&mut reader, value_type)?;
    }
    None
}

fn skip_value(reader: &mut impl Read, value_type: u32) -> Option<()> {
    match value_type {
        TYPE_STRING => {
            let bytes = read_u64(reader)?;
            skip_bytes(reader, bytes)
        }
        TYPE_ARRAY => {
            let element_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            match scalar_bytes(element_type) {
                Some(width) => skip_bytes(reader, count.checked_mul(width)?),
                // Arrays of strings (the tokenizer) or of arrays.
                None => (0..count).try_for_each(|_| skip_value(reader, element_type)),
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
        temp_dflash_draft_file as draft_file, temp_model_file_with_architecture,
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
}
