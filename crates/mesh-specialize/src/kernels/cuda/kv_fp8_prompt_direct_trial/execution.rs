//! CUDA launch ABI and guarded allocations for the direct/scratch comparison.
use super::Fixture;
use crate::kernels::cuda::driver::{Buffer, Context, Function, Module};
use anyhow::Result;
use std::ffi::c_void;

pub(super) const SHARED: u32 = 98_304;
const GUARD: usize = 64;

pub(super) fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(data)?;
    Ok(buffer)
}

fn scratch(ctx: &Context, size: usize) -> Result<Buffer<'_>> {
    upload(ctx, &vec![0xa5; size + GUARD])
}

pub(super) fn guarded(buffer: &Buffer<'_>) -> Result<(Vec<u8>, bool)> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    let guard = data.split_off(data.len() - GUARD);
    Ok((data, guard.iter().all(|x| *x == 0xa5)))
}

pub(super) struct Buffers<'ctx> {
    q: Buffer<'ctx>,
    k: Buffer<'ctx>,
    v: Buffer<'ctx>,
    ks: Buffer<'ctx>,
    vs: Buffer<'ctx>,
    decoded_k: Buffer<'ctx>,
    decoded_v: Buffer<'ctx>,
    status: Buffer<'ctx>,
    pub output: Buffer<'ctx>,
    pub raw: Buffer<'ctx>,
}

impl<'ctx> Buffers<'ctx> {
    pub(super) fn new(ctx: &'ctx Context, f: &Fixture) -> Result<Self> {
        let codes = |data: &[u8]| {
            let mut padded = data.to_vec();
            padded.resize(f.capacity * 4 * 256, 0x7f);
            upload(ctx, &padded)
        };
        let scales = |data: &[u16]| {
            let mut padded = data.to_vec();
            padded.resize(f.capacity * 4, 0x7e00);
            upload(ctx, &bytes(&padded))
        };
        Ok(Self {
            q: upload(ctx, &bytes(&f.q))?,
            k: codes(&f.k.codes)?,
            v: codes(&f.v.codes)?,
            ks: scales(&f.k.scales_f16)?,
            vs: scales(&f.v.scales_f16)?,
            decoded_k: scratch(ctx, f.capacity * 4 * 256 * 2)?,
            decoded_v: scratch(ctx, f.capacity * 4 * 256 * 2)?,
            status: scratch(ctx, f.capacity * 4 * 4)?,
            output: scratch(ctx, f.q.len() * 2)?,
            raw: scratch(ctx, f.q.len() * 4)?,
        })
    }

    pub(super) fn scratch_guards(&self) -> Result<bool> {
        Ok(guarded(&self.decoded_k)?.1 && guarded(&self.decoded_v)?.1 && guarded(&self.status)?.1)
    }

    pub(super) fn poison_outputs(&self) -> Result<()> {
        self.output.upload(&vec![0xa5; self.output.len()])?;
        self.raw.upload(&vec![0xa5; self.raw.len()])
    }

    pub(super) fn decoded_match(&self, f: &Fixture) -> Result<bool> {
        let live_bytes = (f.rows + f.past) * 4 * 256 * 2;
        let matches = |buffer: &Buffer<'_>, words: &[u16]| -> Result<bool> {
            let mut actual = vec![0; live_bytes];
            buffer.download_at(0, &mut actual)?;
            Ok(actual == bytes(&words[..live_bytes / 2]))
        };
        Ok(matches(&self.decoded_k, &f.decoded_k)? && matches(&self.decoded_v, &f.decoded_v)?)
    }
}

pub(super) struct Kernels<'m, 'ctx> {
    pub control: Function<'m, 'ctx>,
    pub direct: Function<'m, 'ctx>,
    decode: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let control = module.function("attention_prompt_bf16_tiled")?;
        let direct = module.function(crate::kernels::kv_fp8_prompt_direct::KERNEL)?;
        control.set_max_dynamic_shared(SHARED)?;
        direct.set_max_dynamic_shared(SHARED)?;
        Ok(Self {
            control,
            direct,
            decode: module.function("kv_fp8_decode_bf16_width256")?,
        })
    }

    fn decode(&self, b: &Buffers<'_>, f: &Fixture) -> Result<()> {
        let live = (f.past + f.rows) * 4;
        for (codes, scales, output) in [(&b.k, &b.ks, &b.decoded_k), (&b.v, &b.vs, &b.decoded_v)] {
            let mut pointers = [
                codes.pointer(),
                scales.pointer(),
                output.pointer(),
                b.status.pointer(),
            ];
            let mut rows = u32::try_from(live)?;
            let mut args: Vec<*mut c_void> = pointers
                .iter_mut()
                .map(|p| (p as *mut u64).cast())
                .collect();
            args.push((&mut rows as *mut u32).cast());
            // SAFETY: Four disjoint allocated planes cover live width-256 rows and status.
            unsafe {
                self.decode
                    .launch([rows, 1, 1], [256, 1, 1], 0, &mut args)?;
            }
        }
        Ok(())
    }

    pub(super) fn launch(
        &self,
        b: &Buffers<'_>,
        f: &Fixture,
        direct: bool,
        raw: bool,
    ) -> Result<()> {
        if !direct {
            self.decode(b, f)?;
        }
        let mut pointers = if direct {
            vec![
                b.q.pointer(),
                b.k.pointer(),
                b.v.pointer(),
                b.ks.pointer(),
                b.vs.pointer(),
            ]
        } else {
            vec![b.q.pointer(), b.decoded_k.pointer(), b.decoded_v.pointer()]
        };
        pointers.extend([b.output.pointer(), if raw { b.raw.pointer() } else { 0 }]);
        let mut dims = [
            u32::try_from(f.rows)?,
            u32::try_from(f.past)?,
            u32::try_from(f.capacity)?,
        ];
        let mut scale = 0.0625_f32;
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| (p as *mut u64).cast())
            .collect();
        args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast::<c_void>()));
        args.push((&mut scale as *mut f32).cast());
        let function = if direct { &self.direct } else { &self.control };
        // SAFETY: The ABI matches the selected entry, exact extents are allocated and
        // retained through synchronization. The default stream orders decode before tiled.
        unsafe {
            function.launch(
                [u32::try_from(f.rows.div_ceil(64))?, 24, 1],
                [128, 1, 1],
                SHARED,
                &mut args,
            )
        }
    }
}
