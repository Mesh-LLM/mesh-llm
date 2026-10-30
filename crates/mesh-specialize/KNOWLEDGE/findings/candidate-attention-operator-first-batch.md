# Private attention candidate operator trials

2026-10-13: source handoff only. No registration, compilation, fixture execution,
CUDA execution, sanitizer run, Miri run, model qualification, or timing measurement
was performed. Revision, device, driver, clocks, and toolchain identity are not
captured. The parent owns integration and execution. Existing attention_v2_trial
resolves v1 entries and cannot qualify these candidates.

## Invocation and exact resources

Register the private CUDA module and invoke `candidate_attention_trial::run_m1`
or `run_fp8` with candidate PTX and an SM120 device ordinal. Both return
`anyhow::Result<serde_json::Value>`. Missing symbols, unsafe extents, changed guards,
invalid partials, or CUDA errors fail rather than substitute a kernel. Numerical
failures set `all_passed=false`. Retain the complete JSON and actual build identity.
Run focused `candidate_attention_trial` fixture tests after registration, then
normal GPU execution and memcheck, synccheck, and racecheck through the parent lane.

M1 explicitly resolves `attention_split_fine_bf16_v2`, its `_position` entry, and
`attention_split_reduce_bf16`. FP8 explicitly resolves
`attention_split_fine_fp8_v2`, its `_position` entry, and the same reducer. JSON
queries each exact entry's registers, static shared bytes, local bytes, and maximum
threads through the unchanged driver resource API. Expected partial static shared
is 49,152 bytes. Actual registers and spills remain unmeasured until execution.

All cases use Q24/KV4/D256, scale 0.0625, capacity 40960, fixed85 slots,
partial grid `[4,85,1]`, block `[192,1,1]`, dynamic shared0. Slots preserve
`min(85,ceil(capacity/16))`. Reducer grid `[rows*24,1,1]`, block `[256,1,1]`,
dynamic shared0. Workspace has `rows*24*85*258` FP32 elements, records containing
maximum, denominator, and256 unnormalized accumulators. M1 workspace is
2,105,280 bytes, excluding its64-byte trailing guard.

BF16 eager ABI is `q,k,v,partial`, seven u32 values
`rows,24,4,256,past,capacity,slots`, then f32 scale. Position ABI inserts the
device u32 pointer after partial and omits by-value past. FP8 eager ABI is
`q,k_codes,v_codes,k_scale,v_scale,partial`, the same seven u32 values, then
scale. Its position ABI likewise inserts position after partial and omits past.
Reducer ABI is `partial,bf16_out,fp32_out,rows:u32,slots:u32`.

## Checks prepared

M1 tests past0/1/31/32/63/64/105/511/2047/8191/32767 and capacity-2/capacity-1.
FP8 tests all rows2..8 with past1/23/31/32/63/65/8190/32767 and
capacity-rows-1/capacity-rows. This includes required rows2/5/8. Actual past0 is
outside FP8 admission and remains the host v1 fallback, never a candidate pass.
Each shape has uniform scores and nonuniform index-distinct signed inputs with
cancellation. Compressed planes are independently constructed logical codes and
represented scales, not BF16 input masquerading as uncompressed FP8 values.
Signed E4M3 codes, signed zero, code subnormals, and positive FP16 subnormal scales
are included. Negative scales are deliberately excluded because the unchanged
codec admits only strictly positive finite scales. Future capacity tails carry
NaN codes/scales or BF16 NaNs.

Every run uploads initialized inputs and device position, poisons every byte of
partial/raw/BF16 output with two different poisons, and restores64-byte trailing
guards on every allocation. Checks download all elements, verify active finite
partials and exact inactive neutral records, compare every output to the complete
logical FP64 oracle, enforce the unchanged component/L2 budgets and BF16 RNE,
and verify all input bytes, position, and guards unchanged. FP8 uses its own
`run`, `compare`, and `validate_partial`, including codec staging before logical
attention. M1 uses `attention_v2_reference` and explicit M1 partial validation.
Partial checks certify complete writes and neutrality, not an independent
per-split arithmetic oracle. Output arithmetic has the independent logical oracle.

Eager runs precede device-position runs. One owned nonblocking stream captures
partial plus reducer once per row-count/fixture family and instantiates one graph.
Replays keep the same graph, grids, workspace, input/output, and position addresses.
Ingress updates happen outside capture. The replay sequence starts positive
long-to-short-to-long, traverses all prescribed positions, and ends short-to-long.
M1 includes0; FP8 never includes0. RoPE is irrelevant to these prepared Q/K inputs.

## Ownership and limitations

Whole-context completion guards arm before any upload or kernel submission.
Per-ingress guards drain before temporary host fixtures drop; graph guards drain
before graph/module/allocation owners drop. Any drain error or panic aborts the
process without unwinding uncertain CUDA owners. There is no fallible logging
before abort, no swallowed completion error, and no reliance on pooled buffers.
Capture guards abort capture before the enclosing completion guard runs on errors.
CUDA FFI cannot be executed by Miri here. Parent CUDA sanitizer and failure-path
review remain required. LSP on unregistered files is not a compiler pass.

No existing files, numerical budgets, codecs, kernel defaults, registries, or
shared indexes were changed. No operator timing or model speed claim is made.

Local diagnostics requested on all seven Rust files returned only
`rust-analyzer unlinked-file` hints. This provides no type-check evidence.
Each file has fewer than150 total lines, hence fewer than250 pure source lines.
Functions are below the workspace200-line limit. Prepared host tests cover
neutral-record poison rejection, compressed-prefix staging with invalid future
tails, and persistent replay bounds. Tests were not run.

Source removed in this change (refactor(mesh-specialize): drop unregistered host trial sources); see git history.
