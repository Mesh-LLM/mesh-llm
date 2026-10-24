//! Encode prefill K/V rows straight from the prepared BF16 inputs, skipping the scratch append.
use super::{
    super::{
        layers::Step,
        ops::{Args, Enqueue, to_u32},
    },
    Binding, CODE_ROW_BYTES, KvFp8, MAX_LAUNCH_ROWS, Planes, SCALE_BYTES, STATUS_BYTES, THREADS,
    offset,
};
use crate::kernels::kv_dtype;
use anyhow::{Context as _, Result, ensure};

impl Enqueue<'_, '_, '_, '_> {
    /// With the fused preparation flag and FP8 prompt-direct attention (which never reads
    /// the BF16 scratch), encode `[k, v]` rows into the persistent planes in place of
    /// `attention_kv_append` + `kv_fp8_store`. Returns false, launching nothing, otherwise.
    pub(in super::super) fn kv_fp8_fused_encode(
        &self,
        binding: Option<&Binding<'_, '_>>,
        [k, v]: [u64; 2],
        step: &Step,
    ) -> Result<bool> {
        let (Some(binding), Some(kernels)) = (binding, self.attn_prep()) else {
            return Ok(false);
        };
        let kv = binding.kv;
        let first = kv.rows(step.past)?;
        let count = kv.rows(step.rows)?;
        let live = first
            .checked_add(count)
            .context("FP8 KV live row count overflows usize")?;
        ensure!(
            live <= kv.rows(kv.capacity)?,
            "FP8 KV rows exceed configured capacity"
        );
        ensure!(
            (1..=MAX_LAUNCH_ROWS).contains(&count),
            "FP8 KV encode rows must be in 1..={MAX_LAUNCH_ROWS}"
        );
        let rotated = kv_dtype::grouped::from_env()? == kv_dtype::grouped::Mode::On;
        let bases = |planes: Planes| -> Result<[u64; 3]> {
            Ok([
                offset(planes.codes, first, CODE_ROW_BYTES)?,
                offset(planes.scales, first, SCALE_BYTES)?,
                offset(planes.status, first, STATUS_BYTES)?,
            ])
        };
        let (key, value) = (bases(binding.key)?, bases(binding.value)?);
        if rotated {
            let hadamard = self.kernels.kv_fp8_hadamard[0]
                .as_ref()
                .context("Hadamard K encode handle was not resolved")?;
            let args = Args::new().ptrs(&[k]).ptrs(&key).u32(to_u32(count)?);
            self.launch(hadamard, [to_u32(count)?, 1, 1], [128, 1, 1], args)?;
            KvFp8::count(&kv.encode_launches);
        }
        let args = Args::new()
            .ptrs(&[k, v, key[0], value[0], key[1], value[1], key[2], value[2]])
            .u32(to_u32(count)?)
            .u32(u32::from(!rotated));
        let ctas = crate::kernels::attn_prep_fused::kv_encode_grid(count, rotated);
        self.launch(
            &kernels.kv_encode,
            [to_u32(ctas)?, 1, 1],
            [THREADS, 1, 1],
            args,
        )?;
        KvFp8::count(&kv.encode_launches);
        Ok(true)
    }
}
