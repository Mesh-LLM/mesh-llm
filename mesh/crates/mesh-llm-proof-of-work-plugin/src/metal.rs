//! The Metal backend. Metal is loaded at runtime (as mesh-llm-system's
//! hardware survey does) and the kernel is compiled from source by the
//! driver, so building needs no Xcode or Metal toolchain.

use std::ffi::{CStr, CString, c_char, c_void};
use std::time::Duration;

use crate::miner::{Backend, Batch};

type Id = *mut c_void;
type Sel = *mut c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_getClass(name: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_release(object: Id);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: i32 = 1;
const SOURCE: &str = include_str!("native/metal/search.metal");
/// Threads per threadgroup; must match GROUP in the kernel.
pub const GROUP: usize = 256;

fn sel(name: &CStr) -> Sel {
    unsafe { sel_registerName(name.as_ptr()) }
}

/// `objc_msgSend` cast to the exact signature of one message, as arm64
/// requires (it is not variadic there).
macro_rules! send {
    ($obj:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; -> $ret:ty) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
            unsafe { std::mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
        unsafe { f($obj, sel($sel) $(, $arg)*) }
    }};
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}

#[repr(C)]
struct Params {
    midstate: [u32; 8],
    start: u64,
}

/// An Objective-C object we own (from a `new…`/`Create` call).
struct Owned(Id);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { objc_release(self.0) };
        }
    }
}

fn describe(error: Id) -> String {
    if error.is_null() {
        return "unknown error".into();
    }
    let text: Id = send!(error, c"localizedDescription"; -> Id);
    let utf8: *const c_char = send!(text, c"UTF8String"; -> *const c_char);
    if utf8.is_null() {
        "unknown error".into()
    } else {
        unsafe { CStr::from_ptr(utf8) }.to_string_lossy().into()
    }
}

pub struct Metal {
    name: String,
    _device: Owned,
    queue: Owned,
    pipeline: Owned,
    best: Owned,
    groups: usize,
}

impl Metal {
    /// Opens the system's Metal device and builds the search pipeline for
    /// dispatches of `groups * GROUP` nonces.
    pub fn new(groups: usize) -> Result<Self, String> {
        // Foundation first; the handle kept is Metal's.
        let mut metal = std::ptr::null_mut();
        for framework in [
            c"/System/Library/Frameworks/Foundation.framework/Foundation",
            c"/System/Library/Frameworks/Metal.framework/Metal",
        ] {
            metal = unsafe { dlopen(framework.as_ptr(), RTLD_LAZY) };
            if metal.is_null() {
                return Err(format!("cannot load {}", framework.to_string_lossy()));
            }
        }
        let lookup = |name: &CStr| -> Option<unsafe extern "C" fn() -> Id> {
            let symbol = unsafe { dlsym(metal, name.as_ptr()) };
            (!symbol.is_null()).then(|| unsafe { std::mem::transmute(symbol) })
        };
        // As in mesh-llm-system: a command-line process may get nil from
        // MTLCreateSystemDefaultDevice, so fall back to the first device.
        let mut device = lookup(c"MTLCreateSystemDefaultDevice")
            .map_or(std::ptr::null_mut(), |f| unsafe { f() });
        if device.is_null() {
            let devices = Owned(
                lookup(c"MTLCopyAllDevices").map_or(std::ptr::null_mut(), |f| unsafe { f() }),
            );
            if !devices.0.is_null() {
                device = send!(devices.0, c"firstObject"; -> Id);
                if !device.is_null() {
                    let _: Id = send!(device, c"retain"; -> Id);
                }
            }
        }
        if device.is_null() {
            return Err("no Metal device".into());
        }
        let device = Owned(device);
        // Objects the calls below return autoreleased go with this pool.
        let pool = unsafe { objc_autoreleasePoolPush() };
        let name = {
            let text: Id = send!(device.0, c"name"; -> Id);
            let utf8: *const c_char = send!(text, c"UTF8String"; -> *const c_char);
            if utf8.is_null() {
                "unknown GPU".into()
            } else {
                unsafe { CStr::from_ptr(utf8) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        let result = (|| {
            let source = CString::new(SOURCE).unwrap();
            let ns_string = unsafe { objc_getClass(c"NSString".as_ptr()) };
            let source: Id =
                send!(ns_string, c"stringWithUTF8String:", source.as_ptr() => *const c_char; -> Id);
            let mut error: Id = std::ptr::null_mut();
            let library = Owned(send!(device.0, c"newLibraryWithSource:options:error:",
                source => Id, std::ptr::null_mut() => Id, &mut error => *mut Id; -> Id));
            if library.0.is_null() {
                return Err(format!("compiling the kernel: {}", describe(error)));
            }
            let function_name: Id = send!(ns_string, c"stringWithUTF8String:", c"search".as_ptr() => *const c_char; -> Id);
            let function =
                Owned(send!(library.0, c"newFunctionWithName:", function_name => Id; -> Id));
            if function.0.is_null() {
                return Err("kernel function missing".into());
            }
            let pipeline = Owned(
                send!(device.0, c"newComputePipelineStateWithFunction:error:",
                function.0 => Id, &mut error => *mut Id; -> Id),
            );
            if pipeline.0.is_null() {
                return Err(format!("building the pipeline: {}", describe(error)));
            }
            let max: usize = send!(pipeline.0, c"maxTotalThreadsPerThreadgroup"; -> usize);
            if max < GROUP {
                return Err(format!("device allows only {max} threads per threadgroup"));
            }
            let queue = Owned(send!(device.0, c"newCommandQueue"; -> Id));
            // Shared storage (option 0): the CPU reads results directly.
            let best = Owned(
                send!(device.0, c"newBufferWithLength:options:", groups * 16 => usize, 0usize => usize; -> Id),
            );
            if queue.0.is_null() || best.0.is_null() {
                return Err("creating the queue or buffer failed".into());
            }
            Ok((queue, pipeline, best))
        })();
        unsafe { objc_autoreleasePoolPop(pool) };
        let (queue, pipeline, best) = result?;
        Ok(Self {
            name,
            _device: device,
            queue,
            pipeline,
            best,
            groups,
        })
    }
}

impl Backend for Metal {
    fn name(&self) -> String {
        format!("Metal ({})", self.name)
    }

    fn batch_size(&self) -> u64 {
        (self.groups * GROUP) as u64
    }

    /// Hashes nonces `start..start + batch_size()` and returns the best.
    fn search(&self, midstate: &[u32; 8], start: u64) -> Result<Batch, String> {
        let pool = unsafe { objc_autoreleasePoolPush() };
        let result = (|| {
            let params = Params {
                midstate: *midstate,
                start,
            };
            let command: Id = send!(self.queue.0, c"commandBuffer"; -> Id);
            let encoder: Id = send!(command, c"computeCommandEncoder"; -> Id);
            send!(encoder, c"setComputePipelineState:", self.pipeline.0 => Id; -> ());
            send!(encoder, c"setBytes:length:atIndex:",
                (&params as *const Params).cast::<c_void>() => *const c_void,
                size_of::<Params>() => usize, 0usize => usize; -> ());
            send!(encoder, c"setBuffer:offset:atIndex:", self.best.0 => Id, 0usize => usize, 1usize => usize; -> ());
            let groups = MtlSize {
                width: self.groups,
                height: 1,
                depth: 1,
            };
            let threads = MtlSize {
                width: GROUP,
                height: 1,
                depth: 1,
            };
            send!(encoder, c"dispatchThreadgroups:threadsPerThreadgroup:", groups => MtlSize, threads => MtlSize; -> ());
            send!(encoder, c"endEncoding"; -> ());
            send!(command, c"commit"; -> ());
            send!(command, c"waitUntilCompleted"; -> ());
            let error: Id = send!(command, c"error"; -> Id);
            if !error.is_null() {
                return Err(format!("dispatch failed: {}", describe(error)));
            }
            let gpu_start: f64 = send!(command, c"GPUStartTime"; -> f64);
            let gpu_end: f64 = send!(command, c"GPUEndTime"; -> f64);
            let contents: *const u64 = send!(self.best.0, c"contents"; -> *const u64);
            let results = unsafe { std::slice::from_raw_parts(contents, self.groups * 2) };
            let (top, nonce) = results.chunks(2).map(|r| (r[0], r[1])).min().unwrap();
            Ok(Batch {
                top,
                nonce,
                gpu_time: Duration::from_secs_f64((gpu_end - gpu_start).max(0.0)),
            })
        })();
        unsafe { objc_autoreleasePoolPop(pool) };
        result
    }
}
