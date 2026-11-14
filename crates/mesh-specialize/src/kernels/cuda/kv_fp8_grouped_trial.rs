//! Full append -> grouped partial -> reduce check. No device output is its own oracle.
use super::driver::{Buffer, Context, Function, Module};
use crate::{entry_reference::round_bf16, kernels::kv_dtype::grouped};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

#[path = "kv_fp8_grouped_trial/reduce_v2.rs"]
pub(crate) mod reduce_v2;
#[path = "kv_fp8_grouped_trial/reference.rs"]
pub(in crate::kernels::cuda) mod reference;
#[path = "kv_fp8_grouped_trial/verify_v2.rs"]
pub(crate) mod verify_v2;
#[path = "kv_fp8_grouped_trial/warp_query.rs"]
pub(crate) mod warp_query;

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    Ok(data)
}

fn words(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect()
}

fn allocate<'ctx>(ctx: &'ctx Context, data: &[u8]) -> Result<Buffer<'ctx>> {
    let b = Buffer::new(ctx, data.len())?;
    b.upload(data)?;
    Ok(b)
}

/// Args are eight-byte slots; CUDA reads only each declared parameter's own size.
fn launch(
    function: &Function<'_, '_>,
    grid: [u32; 3],
    threads: u32,
    arguments: &[u64],
) -> Result<()> {
    launch_shared(function, grid, threads, 0, arguments)
}

fn launch_shared(
    function: &Function<'_, '_>,
    grid: [u32; 3],
    threads: u32,
    shared: u32,
    arguments: &[u64],
) -> Result<()> {
    let mut storage = arguments.to_vec();
    let mut args: Vec<*mut c_void> = storage.iter_mut().map(|x| (x as *mut u64).cast()).collect();
    // SAFETY: Every call below supplies the exact entry ABI and complete same-context
    // allocations kept live until synchronization, on a little-endian Linux host.
    unsafe { function.launch(grid, [threads, 1, 1], shared, &mut args) }
}

struct Cache<'ctx> {
    key: Buffer<'ctx>,
    value: Buffer<'ctx>,
    key_scale: Buffer<'ctx>,
    value_scale: Buffer<'ctx>,
    key_status: Buffer<'ctx>,
    value_status: Buffer<'ctx>,
    decoded: Buffer<'ctx>,
    decode_status: Buffer<'ctx>,
    capacity: usize,
}

impl<'ctx> Cache<'ctx> {
    fn new(ctx: &'ctx Context, capacity: usize) -> Result<Self> {
        let codes = vec![0x7f; capacity * 4 * 256];
        let scales = vec![0x7e; capacity * 4 * 2];
        let statuses = vec![0xa5; capacity * 4 * 4];
        Ok(Self {
            key: allocate(ctx, &codes)?,
            value: allocate(ctx, &codes)?,
            key_scale: allocate(ctx, &scales)?,
            value_scale: allocate(ctx, &scales)?,
            key_status: allocate(ctx, &statuses)?,
            value_status: allocate(ctx, &statuses)?,
            decoded: allocate(ctx, &vec![0xa5; capacity * 4 * 256 * 2])?,
            decode_status: allocate(ctx, &statuses)?,
            capacity,
        })
    }

    fn append(
        &self,
        module: &Module<'ctx>,
        source: [&Buffer<'ctx>; 2],
        position: &Buffer<'ctx>,
        rows: usize,
        past: usize,
        positional: bool,
    ) -> Result<()> {
        let function = module.function(grouped::APPEND[usize::from(positional)])?;
        launch(
            &function,
            [u32::try_from(rows * 8)?, 1, 1],
            128,
            &[
                source[0].pointer(),
                source[1].pointer(),
                self.key.pointer(),
                self.value.pointer(),
                self.key_scale.pointer(),
                self.value_scale.pointer(),
                self.key_status.pointer(),
                self.value_status.pointer(),
                u64::try_from(rows)?,
                4,
                if positional {
                    position.pointer()
                } else {
                    u64::try_from(past)?
                },
                u64::try_from(self.capacity)?,
            ],
        )
    }

    fn decode(&self, module: &Module<'ctx>, rows: usize) -> Result<()> {
        launch(
            &module.function(grouped::DECODE)?,
            [u32::try_from(rows * 4)?, 1, 1],
            128,
            &[
                self.key.pointer(),
                self.key_scale.pointer(),
                self.decoded.pointer(),
                self.decode_status.pointer(),
                u64::try_from(rows * 4)?,
            ],
        )
    }
}

fn fixture(rows: usize, seed: u32) -> Vec<u16> {
    (0..rows * 4 * 256)
        .map(|i| {
            let x = u32::try_from(i)
                .unwrap_or(0)
                .wrapping_add(seed)
                .wrapping_mul(0x9e37_79b9);
            round_bf16((f32::from((x >> 22) as u16) - 512.0) / 512.0)
        })
        .collect()
}

fn append_prefix(ctx: &Context, module: &Module<'_>, cache: &Cache<'_>, past: usize) -> Result<()> {
    for begin in (0..past).step_by(2048) {
        let count = (past - begin).min(2048);
        let offset = begin * 4 * 256;
        let k = fixture(begin + count, 311);
        let v = fixture(begin + count, 971);
        let k = allocate(ctx, &bytes(&k[offset..]))?;
        let v = allocate(ctx, &bytes(&v[offset..]))?;
        let position = allocate(ctx, &u32::try_from(begin)?.to_le_bytes())?;
        cache.append(module, [&k, &v], &position, count, begin, false)?;
        ctx.synchronize()?;
    }
    Ok(())
}

fn partial_reduce(
    ctx: &Context,
    module: &Module<'_>,
    cache: &Cache<'_>,
    q: &[u16],
    shape: (usize, usize),
    positional: bool,
) -> Result<Vec<u16>> {
    let (rows, past) = shape;
    let q = allocate(ctx, &bytes(q))?;
    let workspace = allocate(ctx, &vec![0xa5; rows * 24 * 85 * 258 * 4])?;
    let output = allocate(ctx, &vec![0xa5; rows * 24 * 256 * 2])?;
    let raw = allocate(ctx, &vec![0xa5; rows * 24 * 256 * 4])?;
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    let mut args = vec![
        q.pointer(),
        cache.key.pointer(),
        cache.value.pointer(),
        cache.key_scale.pointer(),
        cache.value_scale.pointer(),
        workspace.pointer(),
    ];
    if positional {
        args.push(position.pointer());
    }
    args.extend([u64::try_from(rows)?, 24, 4, 256]);
    if !positional {
        args.push(u64::try_from(past)?);
    }
    args.extend([
        u64::try_from(cache.capacity)?,
        85,
        u64::from(0.0625_f32.to_bits()),
    ]);
    let function = module.function(grouped::KERNELS[grouped::kernel_index(rows, positional)])?;
    let shared = grouped::shared_bytes(rows);
    function.set_max_dynamic_shared(shared)?;
    launch_shared(&function, [4, 85, 1], grouped::THREADS, shared, &args)?;
    launch(
        &module.function("attention_split_reduce_bf16")?,
        [u32::try_from(rows * 24)?, 1, 1],
        256,
        &[
            workspace.pointer(),
            output.pointer(),
            raw.pointer(),
            u64::try_from(rows)?,
            85,
        ],
    )?;
    ctx.synchronize()?;
    Ok(words(&download(&output)?))
}

fn correctness(ctx: &Context, module: &Module<'_>, rows: usize, past: usize) -> Result<Value> {
    let live = past + rows;
    let cache = Cache::new(ctx, live + 19)?;
    append_prefix(ctx, module, &cache, past)?;
    let full_k = fixture(live, 311);
    let full_v = fixture(live, 971);
    let offset = past * 4 * 256;
    let k = allocate(ctx, &bytes(&full_k[offset..]))?;
    let v = allocate(ctx, &bytes(&full_v[offset..]))?;
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    cache.append(module, [&k, &v], &position, rows, past, false)?;
    ctx.synchronize()?;
    let eager_cache = (download(&cache.key)?, download(&cache.value)?);
    cache.append(module, [&k, &v], &position, rows, past, true)?;
    cache.decode(module, live)?;
    ctx.synchronize()?;
    let key = download(&cache.key)?;
    let value = download(&cache.value)?;
    let key_scale = words(&download(&cache.key_scale)?);
    let value_scale = words(&download(&cache.value_scale)?);
    let decoded = words(&download(&cache.decoded)?);
    let (unrotated, values) = reference::decode_cache(&key, &value, &key_scale, &value_scale, live);
    let prefix = reference::errors(
        decoded[..live * 4 * 256]
            .iter()
            .map(|x| reference::bf16(*x)),
        unrotated.iter().copied(),
    );
    let q: Vec<_> = fixture(rows * 6, 17);
    let expected = reference::attention(&q, &unrotated, &values, rows, past);
    let mut results = Vec::new();
    for positional in [false, true] {
        let actual = partial_reduce(ctx, module, &cache, &q, (rows, past), positional)?;
        let (max, mean) = reference::errors(
            actual.iter().map(|x| reference::bf16(*x)),
            expected.iter().copied(),
        );
        results.push(json!({"positional":positional,"max_abs_error":max,"mean_abs_error":mean,"all_passed":max<=2e-2 && mean<=2e-3}));
    }
    let statuses = [
        download(&cache.key_status)?,
        download(&cache.value_status)?,
        download(&cache.decode_status)?,
    ];
    let statuses_ok = statuses
        .iter()
        .all(|x| x[..live * 4 * 4].iter().all(|b| *b == 0));
    let append_equal = eager_cache.0 == key && eager_cache.1 == value;
    let prefix_ok = prefix.0 <= 2e-2 && prefix.1 <= 2e-3;
    Ok(
        json!({"rows":rows,"past":past,"partial_reduce":results,"append_position_equal":append_equal,
        "prefix_decode":{"max_abs_error":prefix.0,"mean_abs_error":prefix.1,"all_passed":prefix_ok},
        "statuses_zero":statuses_ok,"all_passed":append_equal && prefix_ok && statuses_ok && results.iter().all(|x|x["all_passed"]==true)}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for past in [0, 2047, 8191, 32767] {
        for rows in 1..=5 {
            cases.push(correctness(&ctx, &module, rows, past)?);
        }
    }
    let all_passed = cases.iter().all(|x| x["all_passed"] == true);
    ensure!(cases.len() == 20, "incomplete grouped check coverage");
    Ok(
        json!({"class":"CHANGED","reference":"host FP64 on dequantized unrotated cache; unquantized BF16 query", "cases":cases,"all_passed":all_passed}),
    )
}
