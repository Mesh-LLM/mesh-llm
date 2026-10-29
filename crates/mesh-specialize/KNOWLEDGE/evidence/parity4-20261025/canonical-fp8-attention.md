# Inactive canonical grouped-FP8 attention lift

Status: authored and source-audited on 2026-10-25. NOT BUILT OR EXECUTED.
No model identity, sanitizer, resource, timing, or throughput result is claimed.

## Mechanism

`fp8_kv_grouped_mma_canonical` and
`fp8_kv_grouped_mma_canonical_position` append to
`kernels/nvptx/kv_fp8_grouped_mma.rs`. They read token from grid.z using the
existing special-register helper. Each token rebases Q by token*24*256 BF16
elements and partial by token*24*slots*258 FP32 elements, leaves every cache
base unchanged, sets rows=1 and past=base+token, then calls the existing
`dispatch::<true>`. The by-value ABI matches ordinary decode. The position
ABI matches ordinary decode-position, with a stream-ordered device u32.

The existing four entries, dispatch, and included decode/verify tile bodies
were not edited. An in-memory comparison against the pre-edit read confirmed
the entire original file prefix equal, ignoring trailing whitespace only.
This is source preservation, not a baseline PTX identity result.

Launch is [4,slots,T], block [256,1,1], dynamic shared 40,320 bytes, T=1..5.
Capacity is 1..262144, slots 1..512, and past+T<=capacity. Q has 24 heads,
K/V four heads, width 256, K Hadamard-rotated E4M3 codes, V unrotated E4M3
codes, and FP16 scales. All appended cache rows must already be published.
Each token inherits the ordinary causal endpoint, 32-key tile traversal,
active=min(ceil((past+token+1)/128),85,slots), FP32 partial arithmetic,
and inactive-slot writes. The 64-key verify body is never used by the lift.

## Standalone trial

`src/kernels/canonical_fp8_attention.rs` owns only inactive launch geometry.
`src/kernels/cuda/canonical_fp8_attention_trial.rs::run(ptx, device)` is the
callable operator entry for parent registration. There is no environment
selector, production caller, registry edit, or Cargo edit.

The trial allocates encoded caches directly, with all appended rows present.
It launches actual `fp8_kv_grouped_mma_decode` separately for each query,
including each query's unchanged `attention_split_reduce_bf16` launch.
It compares all 258 FP32 words in every slot to each candidate ABI, requires
every unused slot to be exactly [-inf,0,0...], and compares every final BF16
bit. Different initial workspace poisons detect omitted writes. Future-cache
poison moves after each query's endpoint, including later appended rows, and
must leave all partial and BF16 prefixes through that query unchanged.
CUDA parameters use actual u64 pointer, u32, and f32 enum payload storage.

There are 21 bounded boundary shapes around lengths 16/32/64/128/256 and
10752/10880. T rotates through 1..5; slots rotate through 1/7/85/97/512.
Ten additional shapes cover every T at past=8192 and 32767 with the ordinary
85-slot session stride. Both candidate ABIs run against ordinary for both
cache poison variants, plus each-query suffix invariance checks.

`reference/canonical_fp8_attention.rs` reuses the unchanged independent host
logical E4M3/FP16 decode, inverse Hadamard, and FP64 softmax from the existing
grouped-attention check. It neither calls candidate arithmetic nor copies
candidate partitions. Acceptance retains the current grouped bound exactly:
max absolute error <=2e-2 and mean absolute error <=2e-3. Full bit equality
against ordinary is a separate mandatory check. Six pure tests are authored
across the geometry and reference files. They have not been executed.

The long cases collect CUDA function registers, static shared bytes, local
bytes, and maximum block threads, and CUDA-event timings over eight warmed
iterations for both candidate ABIs, original per-query decode+reduce, and
existing grouped verify+reduce for T>1. Reports also include workspace size,
launch and CTA counts. These are synthetic operator timings. Event intervals
include any device idle gaps during host enqueue and are not isolated SASS
latency. Hardware traffic/occupancy counters are explicitly NOT COLLECTED.
No actual resource or timing numbers exist yet.

## Parent integration and gates

1. Register `canonical_fp8_attention` under `kernels`, and the trial under
   Linux `kernels::cuda`; route an explicit operator command to `run`.
   Keep all model selectors and production dispatch unchanged.
2. Add the two entries to grouped PTX launch-bound processing with ordinary
   decode's `.maxntid 256,1,1` and `.minnctapersm 2`, not verify's schedule.
   The device module already exists. No new inline-asm instruction was added;
   the token coordinate reuses an existing inventoried helper. Update shared
   inventories if parent registration requires it.
3. Compile host and device code using the supported Just recipes, run rustfmt,
   check, warning-denying Clippy, and the six pure tests. A disconnected module
   cannot be typechecked by source inspection. This worker did not invoke LSP
   because Rust diagnostics may start Cargo, expressly prohibited here.
4. Compare all original entry PTX bodies and resource directives against the
   pre-change baseline on the pinned compiler. Preserved Rust does not prove
   preserved PTX after adding entries.
5. Run the complete standalone operator, retain JSON and actual resources,
   and collect hardware traffic/occupancy counters for the long cases. Do not
   replace ordinary launches with a host imitation of their partition.
6. Run GPU memcheck, racecheck, and synccheck. Miri cannot execute GPU inline
   assembly. Test position updates and repeated graph replay after explicit
   graph integration, with fixed slots and changing past values.
7. Full runtime/model integration, original 8192/256/MTP4 identity, eager and
   graph execution, fresh/reused state, model quality, and request throughput
   remain outside this inactive operator slice and entirely unrun.

No Cargo, build, GPU, SSH, service, commit, or child-agent operation was run.
