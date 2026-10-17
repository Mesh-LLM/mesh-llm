use super::{
    super::driver::{Function, Module},
    buffers::Buffers,
};
use crate::kernels::{
    fp8_verify_path_fixture::{Fixture, SLOTS},
    kv_dtype::MAX_LAUNCH_ROWS,
};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr};

#[derive(Clone, Copy)]
pub(super) enum Arm {
    Direct,
    Predecoded,
    Decode,
    DecodeAttention,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct_fp8_v1_partial_reduce",
            Self::Predecoded => "predecoded_bf16_v2_partial_reduce",
            Self::Decode => "decode_k_v_with_status_writes",
            Self::DecodeAttention => "decode_k_v_with_status_writes_bf16_v2_partial_reduce",
        }
    }
}

pub(super) struct Kernels<'module, 'ctx> {
    direct: Function<'module, 'ctx>,
    bf16: Function<'module, 'ctx>,
    decode: Function<'module, 'ctx>,
    reduce: Function<'module, 'ctx>,
}

impl<'module, 'ctx> Kernels<'module, 'ctx> {
    pub fn load(module: &'module Module<'ctx>) -> Result<Self> {
        Ok(Self {
            direct: module.function("attention_split_fine_fp8")?,
            bf16: module.function("attention_split_fine_bf16_v2")?,
            decode: module.function("kv_fp8_decode_bf16_width256")?,
            reduce: module.function("attention_split_reduce_bf16")?,
        })
    }

    pub fn run(&self, arm: Arm, state: (&Buffers<'_>, &Fixture)) -> Result<()> {
        match arm {
            Arm::Direct => self.attention(true, state),
            Arm::Predecoded => self.attention(false, state),
            Arm::Decode => self.decode(state),
            Arm::DecodeAttention => {
                self.decode(state)?;
                self.attention(false, state)
            }
        }
    }

    fn decode(&self, (buffers, fixture): (&Buffers<'_>, &Fixture)) -> Result<()> {
        let live = fixture.live_rows();
        ensure!(
            live <= MAX_LAUNCH_ROWS,
            "fixture exceeds single decode launch contract"
        );
        for plane in 0..2 {
            let mut pointers = [
                buffers.inputs[1 + plane].pointer(),
                buffers.inputs[3 + plane].pointer(),
                buffers.decoded[plane].pointer(),
                buffers.status[plane].pointer(),
            ];
            let mut rows = u32::try_from(live)?;
            let mut args = [ptr::null_mut::<c_void>(); 5];
            for (arg, value) in args.iter_mut().zip(pointers.iter_mut()) {
                *arg = ptr::from_mut(value).cast();
            }
            args[4] = ptr::from_mut(&mut rows).cast();
            // SAFETY: The verified width256 ABI receives four disjoint aligned live planes,
            // rows <= MAX_LAUNCH_ROWS, and the caller's drain guard retains their owners.
            unsafe {
                self.decode
                    .launch([rows, 1, 1], [256, 1, 1], 0, &mut args)?;
            }
        }
        Ok(())
    }

    fn attention(&self, direct: bool, (buffers, fixture): (&Buffers<'_>, &Fixture)) -> Result<()> {
        let out = &buffers.outputs[usize::from(!direct)];
        let mut pointers = [0_u64; 6];
        pointers[0] = buffers.inputs[0].pointer();
        let count = if direct {
            for (target, source) in pointers[1..5].iter_mut().zip(&buffers.inputs[1..]) {
                *target = source.pointer();
            }
            pointers[5] = out.partial.pointer();
            6
        } else {
            pointers[1] = buffers.decoded[0].pointer();
            pointers[2] = buffers.decoded[1].pointer();
            pointers[3] = out.partial.pointer();
            4
        };
        let mut dims = [
            u32::try_from(fixture.shape.rows)?,
            24,
            4,
            256,
            u32::try_from(fixture.shape.past)?,
            u32::try_from(fixture.shape.capacity)?,
            u32::try_from(SLOTS)?,
        ];
        let mut scale = fixture.shape.scale;
        let mut args = [ptr::null_mut::<c_void>(); 14];
        for (arg, value) in args.iter_mut().zip(&mut pointers[..count]) {
            *arg = ptr::from_mut(value).cast();
        }
        for (arg, value) in args[count..].iter_mut().zip(&mut dims) {
            *arg = ptr::from_mut(value).cast();
        }
        args[count + 7] = ptr::from_mut(&mut scale).cast();
        let function = if direct { &self.direct } else { &self.bf16 };
        // SAFETY: Exact v1 FP8 or v2 BF16 ABI and validated fixed heads/width/extents;
        // all allocations remain live behind the caller's drain guard, with static shared memory.
        unsafe {
            function.launch([4, 85, 1], [192, 1, 1], 0, &mut args[..count + 8])?;
        }
        let mut pointers = [out.partial.pointer(), out.bits.pointer(), out.raw.pointer()];
        let mut dims = [u32::try_from(fixture.shape.rows)?, 85];
        let mut args = [ptr::null_mut::<c_void>(); 5];
        for (arg, value) in args.iter_mut().zip(&mut pointers) {
            *arg = ptr::from_mut(value).cast();
        }
        for (arg, value) in args[3..].iter_mut().zip(&mut dims) {
            *arg = ptr::from_mut(value).cast();
        }
        // SAFETY: Default-stream ordering publishes all partial records before this
        // unchanged reducer. Disjoint outputs and module remain live until the drain.
        unsafe {
            self.reduce
                .launch([dims[0] * 24, 1, 1], [256, 1, 1], 0, &mut args)
        }
    }
}
