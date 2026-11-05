//! Immutable chunk storage for exact state evidence, with bounded read buffers.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const SNAPSHOT_CHUNK_BYTES: usize = 512 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Blob {
    path: PathBuf,
    bytes: usize,
    sha256: String,
}

#[derive(Deserialize, Serialize)]
struct Chunk {
    bytes: usize,
    sha256: String,
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn persist(directory: &Path, suffix: &str, bytes: &[u8]) -> Result<(PathBuf, String)> {
    let sha256 = digest(bytes);
    let path = directory.join(format!("{sha256}-{suffix}"));
    match fs::metadata(&path) {
        Ok(metadata) => {
            existing(&path, &metadata, bytes)?;
            return Ok((path, sha256));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    let mut permissions = file.as_file().metadata()?.permissions();
    permissions.set_readonly(true);
    file.as_file().set_permissions(permissions)?;
    match file.persist_noclobber(&path) {
        Ok(_) => {}
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists => {
            existing(&path, &fs::metadata(&path)?, bytes)?;
        }
        Err(error) => return Err(error.error.into()),
    }
    Ok((path, sha256))
}

fn existing(path: &Path, metadata: &fs::Metadata, bytes: &[u8]) -> Result<()> {
    ensure!(
        metadata.len() == u64::try_from(bytes.len())?,
        "snapshot extent changed"
    );
    ensure!(metadata.permissions().readonly(), "snapshot is writable");
    // The digest only indexes candidates. Deduplication still checks every byte.
    ensure!(
        fs::read(path)? == bytes,
        "snapshot content collision or tampering"
    );
    Ok(())
}

impl Blob {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn capture(
        directory: &Path,
        bytes: usize,
        mut read: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        let mut buffer = vec![0; bytes.min(SNAPSHOT_CHUNK_BYTES)];
        let mut hash = Sha256::new();
        let mut chunks = Vec::new();
        for offset in (0..bytes).step_by(SNAPSHOT_CHUNK_BYTES) {
            let length = buffer.len().min(bytes - offset);
            let data = &mut buffer[..length];
            read(offset, data)?;
            hash.update(&*data);
            let (_, sha256) = persist(directory, "chunk", data)?;
            chunks.push(Chunk {
                bytes: length,
                sha256,
            });
        }
        let (path, _) = persist(directory, "manifest.json", &serde_json::to_vec(&chunks)?)?;
        Ok(Self {
            path,
            bytes,
            sha256: hex::encode(hash.finalize()),
        })
    }

    fn chunks(&self) -> Result<Vec<Chunk>> {
        let metadata = fs::metadata(&self.path)?;
        ensure!(
            metadata.permissions().readonly(),
            "snapshot manifest is writable"
        );
        ensure!(metadata.len() <= 1024 * 1024, "snapshot manifest too large");
        let data = fs::read(&self.path)?;
        let expected_name = format!("{}-manifest.json", digest(&data));
        ensure!(
            self.path
                .file_name()
                .is_some_and(|n| n == expected_name.as_str()),
            "snapshot manifest digest changed"
        );
        let chunks: Vec<Chunk> = serde_json::from_slice(&data)?;
        let mut total = 0_usize;
        for (index, chunk) in chunks.iter().enumerate() {
            ensure!(
                chunk.bytes > 0 && chunk.bytes <= SNAPSHOT_CHUNK_BYTES,
                "invalid snapshot chunk extent"
            );
            ensure!(
                index + 1 == chunks.len() || chunk.bytes == SNAPSHOT_CHUNK_BYTES,
                "short interior snapshot chunk"
            );
            ensure!(
                chunk.sha256.len() == 64 && chunk.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid snapshot chunk hash"
            );
            total = total
                .checked_add(chunk.bytes)
                .context("snapshot extent overflow")?;
        }
        ensure!(total == self.bytes, "snapshot extent changed");
        Ok(chunks)
    }

    fn chunk_path(&self, chunk: &Chunk) -> Result<PathBuf> {
        Ok(self
            .path
            .parent()
            .context("snapshot has no directory")?
            .join(format!("{}-chunk", chunk.sha256)))
    }

    fn read_chunk(&self, chunk: &Chunk) -> Result<Vec<u8>> {
        let path = self.chunk_path(chunk)?;
        let metadata = fs::metadata(&path)?;
        ensure!(
            metadata.permissions().readonly() && metadata.len() == u64::try_from(chunk.bytes)?,
            "snapshot chunk metadata changed"
        );
        let data = fs::read(path)?;
        ensure!(
            digest(&data) == chunk.sha256,
            "snapshot chunk digest changed"
        );
        Ok(data)
    }

    pub fn all_zero(&self) -> Result<bool> {
        let mut zero = true;
        let mut hash = Sha256::new();
        for chunk in self.chunks()? {
            let data = self.read_chunk(&chunk)?;
            hash.update(&data);
            zero &= data.iter().all(|&b| b == 0);
        }
        ensure!(
            hex::encode(hash.finalize()) == self.sha256,
            "snapshot digest changed"
        );
        Ok(zero)
    }

    pub fn compare(&self, label: &str, other: &Self) -> Result<()> {
        ensure!(self.bytes == other.bytes, "{label}: extent mismatch");
        let a = self.chunks()?;
        let b = other.chunks()?;
        ensure!(a.len() == b.len(), "{label}: chunk count mismatch");
        // Until the first differing byte, right equals left byte-for-byte, so its running
        // digest is the left one; it is forked from the left prefix at the first difference.
        let (mut left_hash, mut right_hash) = (Sha256::new(), None::<Sha256>);
        let (mut offset, mut mismatch) = (0, None);
        for (left, right) in a.iter().zip(&b) {
            let l = self.read_chunk(left)?;
            // The same canonical file was just verified (readonly, extent, digest) by
            // read_chunk above; one verified file is byte-identical to itself.
            if right.bytes == left.bytes && other.chunk_path(right)? == self.chunk_path(left)? {
                left_hash.update(&l);
                if let Some(hash) = &mut right_hash {
                    hash.update(&l);
                }
                offset += l.len();
                continue;
            }
            let r = other.read_chunk(right)?;
            ensure!(l.len() == r.len(), "{label}: chunk extent mismatch");
            let position = l.iter().zip(&r).position(|(x, y)| x != y);
            if let (Some(at), None) = (position, &mismatch) {
                mismatch = Some((offset + at, l[at], r[at]));
                right_hash = Some(left_hash.clone());
            }
            left_hash.update(&l);
            if let Some(hash) = &mut right_hash {
                hash.update(&r);
            }
            offset += l.len();
        }
        let left_digest = hex::encode(left_hash.finalize());
        let right_digest =
            right_hash.map_or_else(|| left_digest.clone(), |h| hex::encode(h.finalize()));
        ensure!(
            left_digest == self.sha256 && right_digest == other.sha256,
            "{label}: snapshot digest changed"
        );
        if let Some((at, l, r)) = mismatch {
            anyhow::bail!("{label}: first mismatch byte {at}: {l} != {r}");
        }
        Ok(())
    }
}
