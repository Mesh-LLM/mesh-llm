//! One poisoned launch of a small-T verify kernel and its downloaded output planes.

use super::super::driver::{Buffer, Context, Module};
use anyhow::Result;
use std::{ffi::c_void, iter};

/// Words past the `tokens * n` extent that the kernel must leave poisoned.
const GUARD_WORDS: usize = 64;
/// Poison byte: BF16 `0xffff` and FP32 `0xffff_ffff` are both NaN, so a word the kernel
/// never wrote fails the finiteness check as well as the unwritten count.
const POISON: u8 = 0xff;
const POISON_BF16: u16 = 0xffff;
const POISON_F32: u32 = u32::MAX;

pub(in crate::kernels::cuda) struct Launch<'a> {
    pub(in crate::kernels::cuda) kernel: &'static str,
    pub(in crate::kernels::cuda) grid: u32,
    pub(in crate::kernels::cuda) threads: u32,
    /// Device inputs in kernel parameter order.
    pub(in crate::kernels::cuda) inputs: &'a [&'a [u8]],
    /// Output elements, `tokens * n`.
    pub(in crate::kernels::cuda) outputs: usize,
    /// The kernel takes an FP32 raw plane after the BF16 plane.
    pub(in crate::kernels::cuda) raw: bool,
    /// Trailing 32-bit parameters: `u32` dimensions, then `f32` bits.
    pub(in crate::kernels::cuda) scalars: &'a [u32],
    /// Dynamic shared bytes (0 for the static-shared verify entries).
    pub(in crate::kernels::cuda) shared: u32,
}

pub(in crate::kernels::cuda) struct Planes {
    pub(in crate::kernels::cuda) values: Vec<u16>,
    /// Empty when the kernel has no raw plane.
    pub(in crate::kernels::cuda) raw: Vec<f32>,
    /// No guard word past either plane was written.
    pub(in crate::kernels::cuda) guard_intact: bool,
}

impl Planes {
    /// Output words still bitwise equal to the poison.
    pub(in crate::kernels::cuda) fn unwritten(&self) -> usize {
        let values = self.values.iter().filter(|&&w| w == POISON_BF16).count();
        let raw = self
            .raw
            .iter()
            .filter(|v| v.to_bits() == POISON_F32)
            .count();
        values + raw
    }
}

pub(in crate::kernels::cuda) fn run(
    context: &Context,
    module: &Module<'_>,
    launch: &Launch<'_>,
) -> Result<Planes> {
    let extent = launch.outputs + GUARD_WORDS;
    let inputs = launch
        .inputs
        .iter()
        .map(|bytes| upload(context, bytes))
        .collect::<Result<Vec<_>>>()?;
    let values = upload(context, &vec![POISON; extent * 2])?;
    let raw = launch
        .raw
        .then(|| upload(context, &vec![POISON; extent * 4]))
        .transpose()?;
    let mut pointers: Vec<u64> = inputs
        .iter()
        .chain(iter::once(&values))
        .chain(raw.iter())
        .map(Buffer::pointer)
        .collect();
    let mut scalars = launch.scalars.to_vec();
    let mut args = pointers
        .iter_mut()
        .map(|pointer| (pointer as *mut u64).cast::<c_void>())
        .chain(
            scalars
                .iter_mut()
                .map(|scalar| (scalar as *mut u32).cast::<c_void>()),
        )
        .collect::<Vec<_>>();
    let function = module.function(launch.kernel)?;
    if launch.shared > 0 {
        function.set_max_dynamic_shared(launch.shared)?;
    }
    // SAFETY: `args` point at live host values in kernel parameter order: one u64 device
    // pointer per input, the BF16 plane, the FP32 plane when the kernel has one, then the
    // u32/f32 scalars (both four bytes). The caller sizes every input for the kernel's
    // `n`, `k`, `tokens`; the output planes cover `tokens * n` plus guard words. Grid,
    // block and dynamic shared bytes are the entry's documented launch shape, and every
    // buffer outlives the synchronize below.
    unsafe {
        function.launch(
            [launch.grid, 1, 1],
            [launch.threads, 1, 1],
            launch.shared,
            &mut args,
        )?;
    }
    context.synchronize()?;
    let mut all_values = words(&values, extent)?;
    let mut all_raw = match &raw {
        Some(buffer) => floats(buffer, extent)?,
        None => Vec::new(),
    };
    let value_guard = all_values.split_off(launch.outputs);
    let raw_guard = if all_raw.is_empty() {
        Vec::new()
    } else {
        all_raw.split_off(launch.outputs)
    };
    let guard_intact = value_guard.iter().all(|&w| w == POISON_BF16)
        && raw_guard.iter().all(|v| v.to_bits() == POISON_F32);
    Ok(Planes {
        values: all_values,
        raw: all_raw,
        guard_intact,
    })
}

fn upload<'ctx>(context: &'ctx Context, bytes: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(context, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn floats(buffer: &Buffer<'_>, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0; count * 4];
    buffer.download(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn words(buffer: &Buffer<'_>, count: usize) -> Result<Vec<u16>> {
    let mut bytes = vec![0; count * 2];
    buffer.download(&mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}
