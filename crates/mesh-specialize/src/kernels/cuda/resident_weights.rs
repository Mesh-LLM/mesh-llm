use crate::{
    artifact::{
        model_source::ModelArtifact,
        schema::{DType, Object, ObjectKind},
    },
    engine::layout::Layout,
};
use anyhow::{Context as _, Result, anyhow, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

use super::driver::{Buffer, Context};

const VERIFY_CHUNK_BYTES: usize = 1024 * 1024;

/// Tensor objects copied into one device arena and verified by readback.
pub(super) struct ResidentWeights<'ctx> {
    arena: Buffer<'ctx>,
    layout: Layout,
    objects: Vec<Object>,
}

impl<'ctx> ResidentWeights<'ctx> {
    /// Copy verified tensor objects into a single canonical arena.
    ///
    /// The artifact reader rechecks each object's digest while streaming it into
    /// the arena. The arena remains local and is dropped if any copy or hash check
    /// fails, so no partially loaded weight set is returned.
    pub(super) fn load(
        context: &'ctx Context,
        artifact: &mut ModelArtifact,
        objects: &[Object],
    ) -> Result<Self> {
        validate_objects(artifact, objects)?;
        let layout = Layout::new(
            objects
                .iter()
                .map(|object| (object.name.clone(), object.length)),
        )?;
        let arena_bytes =
            usize::try_from(layout.bytes).context("weight arena size does not fit usize")?;
        let arena = Buffer::new_tagged(context, arena_bytes, super::driver::Category::Weights)?;
        for object in objects {
            copy_object_to_arena(artifact, &arena, &layout, object)?;
        }
        Ok(Self {
            arena,
            layout,
            objects: objects.to_vec(),
        })
    }

    pub(super) fn context(&self) -> &'ctx Context {
        self.arena.context()
    }
    /// Return the device pointer at the start of a named tensor region.
    pub(super) fn pointer(&self, name: &str) -> Result<u64> {
        let region = self.layout.region(name)?;
        self.arena
            .pointer()
            .checked_add(region.offset)
            .ok_or_else(|| anyhow!("resident weight device pointer offset overflows for `{name}`"))
    }

    /// Return the canonical arena layout.
    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.arena.belongs_to(context)
    }

    /// Metadata for a tensor owned by this resident arena.
    pub(super) fn object(&self, name: &str) -> Result<&Object> {
        self.objects
            .iter()
            .find(|object| object.name == name)
            .ok_or_else(|| anyhow!("resident weight object `{name}` is missing"))
    }

    /// Bind an exact row-major tensor view while keeping ownership with the arena.
    pub(super) fn tensor(
        &self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        bytes: u64,
    ) -> Result<u64> {
        let object = self.object(name)?;
        ensure!(
            object.kind == ObjectKind::Tensor
                && object.dtype == dtype
                && object.layout == "safetensors-row-major-v1"
                && object.shape == shape
                && object.length == bytes,
            "resident tensor metadata mismatch: {name}"
        );
        self.pointer(name)
    }

    /// Bounded immutable readback for diagnostic projection oracles.
    pub(super) fn read_range(&self, name: &str, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let region = self.layout.region(name)?;
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| anyhow!("diagnostic range overflow"))?;
        ensure!(
            u64::try_from(end)? <= region.length,
            "diagnostic read exceeds tensor extent"
        );
        let arena_offset = usize::try_from(region.offset)?
            .checked_add(offset)
            .ok_or_else(|| anyhow!("diagnostic arena offset overflow"))?;
        self.arena.download_at(arena_offset, bytes)
    }

    /// Read one immutable scale during binding, never during a forward operation.
    pub(super) fn positive_scalar(&self, name: &str) -> Result<f32> {
        self.tensor(name, DType::F32, &[1], 4)?;
        let offset = usize::try_from(self.layout.region(name)?.offset)?;
        let mut bytes = [0; 4];
        self.arena.download_at(offset, &mut bytes)?;
        let value = f32::from_le_bytes(bytes);
        ensure!(
            value.is_finite() && value > 0.0,
            "invalid resident scale: {name}"
        );
        Ok(value)
    }

    /// Read back and hash each tensor in bounded chunks.
    ///
    /// Hash mismatches are reported as `matches: false`; driver transfer errors
    /// are returned as errors. No whole-object host allocation is made.
    pub(super) fn verify(&self) -> Result<Vec<Value>> {
        let mut reports = Vec::with_capacity(self.objects.len());
        for object in &self.objects {
            reports.push(verify_object(&self.arena, &self.layout, object)?);
        }
        Ok(reports)
    }
}

fn validate_objects(artifact: &ModelArtifact, objects: &[Object]) -> Result<()> {
    let directory = artifact.directory();
    for object in objects {
        ensure!(
            matches!(&object.kind, ObjectKind::Tensor),
            "resident weights only accept tensor objects: {}",
            object.name
        );
        let index = directory
            .objects
            .binary_search_by(|candidate| candidate.name.as_str().cmp(&object.name))
            .map_err(|_| {
                anyhow!(
                    "resident weight object is absent from the artifact: {}",
                    object.name
                )
            })?;
        ensure!(
            &directory.objects[index] == object,
            "resident weight metadata does not match the artifact for {}",
            object.name
        );
    }
    Ok(())
}

fn copy_object_to_arena(
    artifact: &mut ModelArtifact,
    arena: &Buffer<'_>,
    layout: &Layout,
    object: &Object,
) -> Result<()> {
    let region = layout.region(&object.name)?;
    let offset =
        usize::try_from(region.offset).context("weight region offset does not fit usize")?;
    let length =
        usize::try_from(region.length).context("weight region length does not fit usize")?;
    let mut sink = BufferRegionSink::new(arena, offset, length);
    let copied = artifact
        .copy_object(&object.name, &mut sink)
        .with_context(|| format!("stream artifact tensor {} into device arena", object.name))?;
    ensure!(
        copied == object.length,
        "artifact tensor {} copied {copied} bytes, expected {}",
        object.name,
        object.length
    );
    sink.finish(&object.name)
}

fn verify_object(arena: &Buffer<'_>, layout: &Layout, object: &Object) -> Result<Value> {
    let region = layout.region(&object.name)?;
    let region_offset =
        usize::try_from(region.offset).context("weight region offset does not fit usize")?;
    let object_bytes =
        usize::try_from(object.length).context("weight length does not fit usize")?;
    let mut chunk = vec![0_u8; object_bytes.min(VERIFY_CHUNK_BYTES)];
    let mut position = 0_usize;
    let mut digest = Sha256::new();
    while position < object_bytes {
        let chunk_bytes = (object_bytes - position).min(VERIFY_CHUNK_BYTES);
        let offset = region_offset
            .checked_add(position)
            .context("weight readback offset overflows usize")?;
        arena
            .download_at(offset, &mut chunk[..chunk_bytes])
            .with_context(|| format!("read back resident tensor {}", object.name))?;
        digest.update(&chunk[..chunk_bytes]);
        position = position
            .checked_add(chunk_bytes)
            .context("weight readback position overflows usize")?;
    }
    let sha256 = hex::encode(digest.finalize());
    Ok(json!({
        "name": object.name,
        "bytes": object.length,
        "sha256": sha256,
        "matches": sha256 == object.sha256,
    }))
}

pub(super) struct BufferRegionSink<'buffer, 'ctx> {
    arena: &'buffer Buffer<'ctx>,
    region_offset: usize,
    region_length: usize,
    written: usize,
}

impl<'buffer, 'ctx> BufferRegionSink<'buffer, 'ctx> {
    pub(super) fn new(
        arena: &'buffer Buffer<'ctx>,
        region_offset: usize,
        region_length: usize,
    ) -> Self {
        Self {
            arena,
            region_offset,
            region_length,
            written: 0,
        }
    }

    pub(super) fn finish(self, name: &str) -> Result<()> {
        ensure!(
            self.written == self.region_length,
            "artifact tensor {name} copied {} bytes, expected {}",
            self.written,
            self.region_length
        );
        Ok(())
    }
}

impl Write for BufferRegionSink<'_, '_> {
    fn write(&mut self, source: &[u8]) -> io::Result<usize> {
        if source.is_empty() {
            return Ok(0);
        }
        let end = checked_sink_end(self.region_length, self.written, source.len())?;
        let offset = self
            .region_offset
            .checked_add(self.written)
            .ok_or_else(|| sink_error("device arena offset overflows usize"))?;
        self.arena
            .upload_at(offset, source)
            .map_err(|error| io::Error::other(error.to_string()))?;
        self.written = end;
        Ok(source.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn checked_sink_end(
    region_length: usize,
    position: usize,
    write_length: usize,
) -> io::Result<usize> {
    let end = position
        .checked_add(write_length)
        .ok_or_else(|| sink_error("artifact tensor write range overflows usize"))?;
    if position > region_length || end > region_length {
        return Err(sink_error(
            "artifact tensor write exceeds its device region",
        ));
    }
    Ok(end)
}

fn sink_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::checked_sink_end;

    #[test]
    fn sink_range_accepts_exact_end_and_rejects_overrun() {
        assert_eq!(checked_sink_end(8, 4, 4).unwrap(), 8);
        assert!(checked_sink_end(8, 7, 2).is_err());
    }

    #[test]
    fn sink_range_rejects_position_overflow() {
        assert!(checked_sink_end(usize::MAX, usize::MAX, 1).is_err());
    }
}
