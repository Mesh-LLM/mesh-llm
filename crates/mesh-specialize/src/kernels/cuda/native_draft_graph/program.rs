//! Prebound launch records. No resolution or allocation occurs during capture.
use super::super::driver::{Buffer, Context, Function, Module, graph::Stream};
use anyhow::{Context as _, Result};
use std::{collections::BTreeMap, ffi::c_void};

pub(super) enum Arg {
    Pointer(u64),
    Word(u32),
    Float(f32),
}
impl Arg {
    fn address(&mut self) -> *mut c_void {
        match self {
            Self::Pointer(value) => std::ptr::from_mut(value).cast(),
            Self::Word(value) => std::ptr::from_mut(value).cast(),
            Self::Float(value) => std::ptr::from_mut(value).cast(),
        }
    }
}

pub(super) struct Launch<'m, 'ctx> {
    function: Function<'m, 'ctx>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    args: Vec<Arg>,
}

pub(super) struct Program<'m, 'ctx> {
    pub(super) module: &'m Module<'ctx>,
    pub(super) buffers: BTreeMap<&'static str, Buffer<'ctx>>,
    launches: Vec<Launch<'m, 'ctx>>,
    pub(super) pdl: crate::kernels::pdl::Mode,
}

impl<'m, 'ctx> Program<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>) -> Result<Self> {
        Ok(Self {
            module,
            buffers: BTreeMap::new(),
            launches: Vec::new(),
            pdl: crate::kernels::pdl::current()?,
        })
    }
    pub(super) fn allocate(
        &mut self,
        context: &'ctx Context,
        name: &'static str,
        bytes: usize,
    ) -> Result<u64> {
        anyhow::ensure!(
            !self.buffers.contains_key(name),
            "duplicate draft graph buffer {name}"
        );
        let buffer = Buffer::new(context, bytes)?;
        let pointer = buffer.pointer();
        self.buffers.insert(name, buffer);
        Ok(pointer)
    }
    pub(super) fn buffer(&self, name: &str) -> Result<&Buffer<'ctx>> {
        self.buffers
            .get(name)
            .with_context(|| format!("draft graph buffer {name} missing"))
    }
    pub(super) fn pointer(&self, name: &str) -> Result<u64> {
        Ok(self.buffer(name)?.pointer())
    }
    pub(super) fn bind(
        &mut self,
        entry: &str,
        grid: [u32; 3],
        threads: u32,
        args: Vec<Arg>,
    ) -> Result<()> {
        self.bind_shared(entry, (grid, threads, 0), args)
    }
    /// Dynamic shared above 48 KiB is raised here, before capture, never during it.
    pub(super) fn bind_shared(
        &mut self,
        entry: &str,
        (grid, threads, shared): ([u32; 3], u32, u32),
        args: Vec<Arg>,
    ) -> Result<()> {
        let function = self.module.function(entry).with_context(|| {
            format!("MESH_SPECIALIZE_MTP_DRAFT_GRAPH: resolve {entry}; rebuild PTX")
        })?;
        anyhow::ensure!(
            args.len() <= 16 && function.max_threads_per_block()? >= i32::try_from(threads)?,
            "draft graph launch limit exceeded"
        );
        if shared > 0 {
            function.set_max_dynamic_shared(shared)?;
        }
        self.launches.push(Launch {
            function,
            grid,
            block: [threads, 1, 1],
            shared,
            args,
        });
        Ok(())
    }
    /// # Safety
    /// The caller retains all bound weight, state and buffer owners through capture and replay.
    pub(super) unsafe fn enqueue(&mut self, stream: &Stream<'_>) -> Result<()> {
        let active = stream.enter()?;
        for launch in &mut self.launches {
            let mut args = [std::ptr::null_mut(); 16];
            for (slot, value) in args.iter_mut().zip(&mut launch.args) {
                *slot = value.address();
            }
            // SAFETY: FFI arguments are typed storage alive for this call. The checked
            // builder fixes every ABI and extent; the caller retains captured owners.
            unsafe {
                active.launch_shared_pdl(
                    &launch.function,
                    (launch.grid, launch.block, launch.shared),
                    &mut args[..launch.args.len()],
                    self.pdl,
                    true,
                )?;
            }
        }
        Ok(())
    }
}
