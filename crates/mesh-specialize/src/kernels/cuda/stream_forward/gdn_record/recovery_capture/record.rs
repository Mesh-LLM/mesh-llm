use super::super::{Dims, GdnRecord};
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::SIZES, recovery_record_payload,
};
use anyhow::{Result, ensure};

impl GdnRecord<'_, '_> {
    pub(crate) fn recovery_admitted(&self) -> bool {
        self.fused.is_some()
            && self.batched.is_some()
            && self.layers == 48
            && self.dims
                == Dims {
                    key_heads: 16,
                    value_heads: 48,
                    width: 128,
                }
    }

    pub(crate) fn recovery_payload(&self, ordinal: usize) -> Result<[Vec<u8>; 6]> {
        let layout = &self.layout;
        let offsets = [
            layout.pre_state,
            layout.pre_history,
            layout.k,
            layout.decay,
            layout.delta,
            layout.qkv,
        ];
        let sizes = [SIZES[0], SIZES[1], SIZES[3], SIZES[6], 49152, 40960];
        let bytes = self.raw_recovery_payload(ordinal)?;
        recovery_record_payload::check(&bytes, &offsets, &sizes)?;
        Ok(std::array::from_fn(|index| {
            bytes[offsets[index]..offsets[index] + sizes[index]].to_vec()
        }))
    }

    pub(crate) fn raw_recovery_payload(&self, ordinal: usize) -> Result<Vec<u8>> {
        ensure!(ordinal < self.layers, "record ordinal out of bounds");
        let mut bytes = vec![0; self.layout.stride];
        self.buffer
            .download_at(ordinal * self.layout.stride, &mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn poison_recovery_payload(&self) -> Result<()> {
        let poison = vec![255; 1024 * 1024];
        for offset in (0..self.buffer.len()).step_by(poison.len()) {
            self.buffer.upload_at(
                offset,
                &poison[..(self.buffer.len() - offset).min(poison.len())],
            )?;
        }
        self.buffer.context().synchronize()
    }
}
