# Append-time FP16 V, private first batch

## Status and boundary

Prepared on 2026-10-13 for continuation item 2. This is Rust-only source and
unexecuted independent fixtures, not an integrated runtime feature. No existing
file was edited. No module registration, Cargo, rustc, PTX build, SSH, GPU run,
install, Git mutation, or delegation occurred. No qualification or speed claim.

The continuation ledger records checkpoint
`20315d79ba8bc74f1f7d35049638247335ff9e03`. That is the document's checkpoint,
not a fresh Git observation. The parent must pin the actual revision and this
overlay before integration. Device, driver, compiler, clocks, register count,
spills, runtime, and throughput are not measured. The intended prompt geometry
is Qwen D256, 24 query heads, four KV heads; no model artifact was opened.

## Delivered files

All paths below are relative to `crates/mesh-specialize/`.

| File | Responsibility |
| --- | --- |
| `kernels/nvptx/attention_v_fp16.rs` | Frozen append entry, V conversion using the existing RNE packer |
| `kernels/nvptx/attention_v_fp16/prompt.rs` | Private non-pipelined prompt entry and ordered staging loop |
| `kernels/nvptx/attention_v_fp16/prompt_math.rs` | QK, softmax, FP16 PV, and normalization in control order |
| `kernels/nvptx/attention_v_fp16/tiles.rs` | Private shared tile addressing and output stores |
| `reference/attention_v_fp16.rs` | Independent FP64 binary16 lattice-search conversion oracle |
| `reference/attention_v_fp16/cache.rs` | Checked logical append oracle |
| `reference/attention_v_fp16/fixtures.rs` | Literal conversion words and append/cache fixtures |
| `reference/attention_v_fp16/prompt.rs` | Selected-channel FP64 logical attention over represented FP16 V |
| `reference/attention_v_fp16/tests.rs` | Conversion, append, causal/GQA, and distinct-score fixtures |
| `reference/attention_v_fp16/abi_tests.rs` | Argument-order/type checks against read-only entries |
| `src/kernels/kv_v_format.rs` | Checked process selector and immutable session contract |
| `src/kernels/kv_v_format/access.rs` | Closed typed writer/reader entry inventory |
| `src/kernels/kv_v_format/error.rs` | Typed construction/dispatch/state-copy errors |
| `src/kernels/kv_v_format/tests.rs` | Default, malformed selector, compatibility, and scope tests |
| `KNOWLEDGE/findings/append-fp16-v-first-batch.md` | This handoff and compatibility inventory |

## Frozen entries and launch requirements

```rust
attention_kv_append_v_fp16(
    k: *const u16, v: *const u16,
    cache_k: *mut u16, cache_v: *mut u16,
    rows: u32, kv_heads: u32, width: u32, past: u32, capacity: u32,
)

attention_prompt_v_fp16(
    q: *const u16, cache_k: *const u16, cache_v: *const u16,
    output: *mut u16, raw: *mut f32,
    rows: u32, past: u32, capacity: u32, scale: f32,
)
```

Both are `unsafe extern "ptx-kernel"` entries with unmangled names. Append has
exactly the existing `attention_kv_append` argument types/order. Prompt has
exactly the existing `attention_prompt_bf16` argument types/order. The source
ABI tests compare these declarations; compiled ABI verification remains pending.

| Requirement | Append | Prompt |
| --- | --- | --- |
| Grid | `[ceil(rows*kv_heads*width/256),1,1]` | `[ceil(rows/64),24,1]` |
| Block | `[256,1,1]` | `[128,1,1]` |
| Dynamic shared | 0 | 98,304 bytes, function maximum must be raised first |
| Rows | 1..=2048 | 1..=2048 |
| Heads/width | KV heads 1..=128, width 2..=256 | 24 Q, four KV, width 256 |
| Capacity | 1..=262144, `past+rows <= capacity` | Same |
| Input | Compact BF16 K/V | Compact BF16 Q, BF16 K cache, FP16 V cache |
| Cache | Token-major `[capacity,kv_heads,width]`, two bytes per element | Token-major `[capacity,4,256]` |
| Output | Only `[past,past+rows)` changes, K copied bitwise | Compact BF16 output, optional FP32 raw plane |
| Alignment | At least u16 alignment | All allocations 16-byte aligned |
| Architecture | NVPTX64, existing `cvt.rn.f16x2.f32` helper | SM80+ instructions, intended SM120 target, uncompiled |

Host must check shape, extents, grid, block, finite positive prompt scale, pointer
ownership, and lifetime before enqueue. Device shape guards return without writes;
they are not a host error-reporting mechanism. Append requires no initialized
destination prefix, but every prefix later read by prompt must already be FP16 V.
Starting the flag on an existing BF16 cache is forbidden. No in-place migration
or back-conversion is supplied. Writes must be disjoint from all read allocations.
Append precedes attention on the same stream. All owners survive the success or
error drain.

Append decodes each BF16 V exactly into FP32 and calls read-only
`attention_prompt_ops::pack_f16x2(value,value)`, retaining its low half. It uses
the same RNE instruction as legacy staged conversion, without saturation or FTZ.
K is untouched bitwise, including signs and payloads. The scalar mapping also
handles odd width and partially filled 256-thread blocks. No new inline assembly
site is added. Parent must register entries and record inherited instruction
dependencies in the assembly inventory during integration, not in this batch.

Prompt privately reproduces the non-pipelined schedule because its high-level
helpers are private to `attention_prompt.rs`. Visible leaf helpers remain shared
and read-only. Arithmetic preserves the BF16 m16n8k16 QK order, quad reductions,
folded-scale exp2/FMA softmax, FP16 probability packing, FP16 m16n8k16 PV order,
FP32 accumulation, reciprocal normalization, and BF16 output rounding. The two
barriers per key block remain. Only `convert_v` disappears between V wait and
publication. Zero-filled tails have the same FP16 positive-zero bits.

The current default prompt kernel is pipelined. The first clean comparison must
hold `MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE=off` in both arms. This batch does
not quietly select a non-pipelined entry when `PIPELINE=on` was requested.

## Session admission and exact rejections

`VStorage::current()` reads `MESH_SPECIALIZE_PROMPT_V_STORAGE` once, retaining
either the parsed value or the error. Absence and exact `bf16` select BF16;
exact `fp16` selects FP16. Empty, whitespace-padded, differently cased, unknown,
and non-Unicode values fail. No trim, fallback, environment mutation, or new
dependency is used. This control is not available in executable dispatch until
the parent registers and wires the module.

`SessionVFormat::from_environment(SessionPlan)` checks the complete immutable
writer/reader list before allocation/append. `entry(access)` rejects an entry
not bound at construction. The contract is cloneable for forks; no setter can
change its format. `ensure_same_storage` rejects copying between different V
formats or dense/compressed encodings even when raw byte extents happen to match.
Layout equality alone is insufficient.

The first-batch FP16 access set is exactly `Writer::AppendFp16` plus
`Reader::PromptFp16`, under `SessionScope::PromptOnly` and `KvDtype::Bf16`.
That scope must be an explicitly bounded operator/prompt-only session. It must
never be inferred from the current call's row count in a generation session.
Every later chunk, including a 1..8-row tail, must use the candidate reader or
reject before mutation. There is no fallthrough to a decode reader.

Representative construction errors:

```text
MESH_SPECIALIZE_PROMPT_V_STORAGE=fp16 is incompatible with attention_split_decode_bf16; its V contract is bf16
MESH_SPECIALIZE_PROMPT_V_STORAGE=fp16 is incompatible with attention_kv_append_position; its V contract is bf16
MESH_SPECIALIZE_PROMPT_V_STORAGE=fp16 requires MESH_SPECIALIZE_KV_DTYPE=bf16; FP8 codecs require BF16 input and scratch
MESH_SPECIALIZE_PROMPT_V_STORAGE=fp16 cannot construct StreamForward: this batch supplies only an eager prompt-only reader; compatible continuation readers and writers are required
```

`ResidentForward`, `NativeDraft`, `Bf16Draft`, `DecodeGraph`, `VerifyGraph`, and
`Diagnostics` get the same explicit unsupported-session rejection even if a
caller supplies only the candidate pair and omits their eventual readers.
BF16 selection does not change existing dispatch. With `KV_DTYPE=fp8`, BF16
selection refers to the existing BF16 codec input/scratch contract, not to the
persistent code bytes. FP8 typed accesses additionally require `KvDtype::Fp8`.
FP8 plus FP16 V is rejected regardless of direct/stage-1 mode.

Parent still owns enforcement at actual session/state/dispatch construction.
The private type cannot prevent a legacy raw-pointer launch that bypasses it.
Do not enable generation merely by swapping the prompt append handle.

## Complete cache compatibility inventory

The requested names `attention_staged.rs`, `attention_warp.rs`,
`attention_unrolled.rs`, and `attention_graph_position.rs` do not exist as device
files. `rg --files` resolved the actual names below. All files in this table
were read or traced at the dtype-sensitive access and caller sites.

| Device writer/reader | Current interpretation | FP16 V result / required work |
| --- | --- | --- |
| `causal_attention.rs::attention_kv_append`, `append_body` | Copies BF16 K and BF16 V | Replace every writer on an FP16 session with candidate append; legacy writer is rejected |
| `causal_attention.rs::causal_attention_bf16`, `attention_body` | `decode_bf16` for K and V, FP64 online arithmetic | Incompatible; distinct FP16 V load/decode implementation required |
| `attention_prompt.rs::attention_prompt_bf16` | BF16 V staged, `convert_v` rounds shared chunks to FP16 | Incompatible with already-FP16 words; private candidate supplied with same ABI |
| `attention_prompt_pipelined.rs::attention_prompt_bf16_pipelined` | Same BF16 V conversion, earlier K prefetch/softmax schedule | Incompatible; separate FP16-cache pipelined reader still required if selected |
| `attention_prompt_ops.rs` | `convert_chunk_bf16_to_f16` interprets input as BF16; `pack_f16x2`, MMA, shared loads are reusable | Candidate reuses packer/load/MMA helpers; must never call staged conversion on FP16 bytes |
| `attention_split.rs` | Stages raw K/V u32 words, both decoded via `math::load_bf16` | All six normal/decode/fine and position entries incompatible; new V decoder required |
| `attention_split_v2.rs` | K/V BF16 unpack by FP32 bit shifts, FP32 FMA | Both fine v2 and position entries incompatible; no implicit compatibility from u16 ABI |
| `attention_staged_fp64.rs` | Scores read K only; coefficient/normalizer stages read workspace; `attention_staged_values_fp64` decodes BF16 V | K/workspace-only stages unaffected; value stage incompatible |
| `attention_warp_fp64.rs::causal_attention_warp_fp64` | BF16 V widened to FP64 | Incompatible; reader variant required |
| `attention_unrolled_fp64.rs::causal_attention_unrolled_fp64` | Calls shared BF16 `attention_body::<true>` | Incompatible; no private shared-body parameter exists for FP16 |
| `attention_online.rs::attention_online_bf16` | BF16 K/V converted to FP32 shared values | Incompatible, including the online-audit secondary reader |
| `graph_position.rs::attention_kv_append_position` | Loads device past and calls BF16 `append_body` | Incompatible writer; candidate has no position append entry |
| `graph_position.rs::causal_attention_bf16_position` | Device past with BF16 `attention_body` | Incompatible reader; preparation-only position entry does not touch V |
| `kv_fp8.rs::kv_fp8_encode_bf16_width256`, `encode_row` | BF16 source decoded by bit shifts | FP16 source would be misread; reject FP8 combination |
| `kv_fp8.rs::kv_fp8_decode_bf16_width256` | E4M3*FP16 scale rounded to BF16 scratch | Writes BF16, not FP16; incompatible with candidate prompt reader |
| `kv_fp8_append.rs::attention_kv_append_fp8[_position]` | Compact BF16 input encoded directly to codes/scales/status | Separate compressed format; candidate combination rejected |
| `attention_split_fp8.rs` all six entries | Codes/scales dequantized to BF16 shared words | Not dense FP16 readers; entire FP8 combination rejected |
| Concurrent private `attention_split_fp8_v2.rs` and `staging.rs` | Codes/scales likewise staged as BF16 | Not integrated and not qualified by this batch; parent must extend closed inventory if registered |
| `attention_split_reduce.rs` | Reads FP32 partials, emits BF16 output | No cache read; unaffected only after a compatible partial writer exists |
| `attention_prepare.rs`, `attention_gate.rs` | Prepared Q/K and BF16 attention output, respectively | Not persistent V readers/writers; unchanged |

Host ownership and callers found by `rg`:

| Host path | Call chain / integration obligation |
| --- | --- |
| `stream_forward.rs::StreamForward::new` | Constructs split/staged/prompt/FP8/graph plans and function handles. Check full V contract before arena/state mutation, retain it in the forward and session |
| `stream_forward/layers.rs::attention` | Binds `.attention.k/.v` or FP8 scratch, chooses append versus position/direct append, then direct/staged/split/prompt/control readers. Rows<=8 select decode/verify even after prompt prefill; every branch must be admitted |
| `stream_forward/functions.rs`, `weights.rs`, `program.rs` | Function selection and raw addresses do not encode V dtype. Parent binds entry identities and formats before any launch |
| `stream_forward/prompt_attention.rs`, `prompt_attention_schedule.rs` | `ninfer` is current default, pipeline on default; prompt admits rows>=9. Candidate requires explicit non-pipelined choice and an explicit prompt-only tail policy |
| `stream_forward/split_attention.rs` | M1 uses v1 decode; rows2..8 use baseline/fine/v2; position forms for graphs. All need compatible readers before FP16 generation/verify is admitted |
| `stream_forward/staged_attention.rs` | M1 value stage BF16; larger rows reach other readers. Must validate every reachable row regime |
| `stream_forward/kv_fp8.rs`, `kv_fp8/direct.rs` | Stage 1 appends BF16 scratch, encodes, decodes prefix back to BF16. Direct mode encodes raw projections and reads codes/scales. Both rejected with FP16 V |
| `stream_forward/{decode_graph,decode_graph_exec,graph_decode,graph_position}.rs` | Position handles resolved independently; captures bind raw state addresses. Need matching FP16 position writer/reader and format in replay identity; auto graph must not conceal a rejected format |
| `stream_forward/{verify,verify_graph,verify_graph_exec}.rs` | Target verify and replay use the same state and position/split readers. Need compatible append, all rows and replay identities before admission |
| `resident_attention_core.rs::{run,run_prompt,append_kv}` | All three resolve `attention_kv_append` independently. `run` chooses profile reader and optional audit, `run_prompt` resolves non-pipelined prompt, `append_kv` only writes. All three must share the session contract |
| `resident_attention.rs::Layer::run` | Target/BF16 draft call `resident_attention_core::run`, so all legacy profiles are rejected for FP16 V |
| `resident_native_mtp_forward/attention.rs` | T1/T5 native draft and teacher paths call `resident_attention_core::run` on `mtp` cache; incompatible |
| `resident_native_mtp_forward/execution/wide.rs` | Wide draft prefill calls `run_prompt`; swapping it alone leaves final T1/T5/draft decode incompatible |
| `resident_native_mtp_forward/execution/wide_kv.rs` | KV-only draft calls `append_kv`; it cannot retain BF16 append after other draft rows switch formats |
| `stream_forward/speculation/decode/draft_prefill.rs` and `draft_prefill/kv.rs` | Drive wide/KV-only draft then final proposal. Native draft session must reject FP16 until all readers exist |
| `resident_model.rs::Session`, `resident_mtp.rs::Session`, `resident_state.rs` | Allocations/forks currently keep only byte layout and cursor. Carry immutable V and KV encoding identity across both target/draft sessions and forks |
| `packages/qwen3_8_27b/{decoder,schedule}.rs`, `resident_mtp.rs::mtp_state_layout` | Dense V has same byte size in either dtype; existing two-byte layout is not proof of interpretation. Compressed and dense state remain distinct |
| `resident_recovery.rs`, `resident_state.rs` copy/read methods | Byte copies/hashes are dtype-neutral but cross-format restore is not. Preserve metadata; check both encodings before partial or whole-state copy |
| `attention_audit.rs`, `attention_core.rs`, `attention_finish.rs`, `resident_attention_trial.rs` | Numerical checks/readbacks and reference comparisons assume BF16 V. Reject candidate diagnostics until they use an explicit FP16 oracle; raw-byte same-format equality remains valid |
| `attention_prompt_trial.rs`, `attention_v2_trial.rs`, staged/warp/unrolled trials | Standalone BF16 fixtures/control allocations remain BF16. Do not redirect them with a global handle swap; use separate candidate buffers and oracle |
| `reference/{causal_attention,attention_online,attention_prompt,qwen_attention_layer}.rs` | Existing host oracles decode BF16 V. New private oracle is separate, not a reinterpretation of their u16 slices |

Teacher and norm files were not edited. Future private M1/verify/FP8 candidates
must not be marked compatible by name similarity. Parent must inspect their actual
V loads and extend the closed inventory deliberately.

## Independent fixtures and checks still to run

Oracle files were created before candidate device code. The conversion oracle
binary-searches finite binary16 numbers by decoded FP64 value and midpoint
distance, independent of the device's conversion instruction. The 27 literal
pairs cover both zeros, BF16 subnormals/minimum normal, FP16 minimum subnormal,
positive/negative zero ties, odd/even subnormal ties, underflow, normal boundary,
signed normal values, largest finite BF16 within FP16 range, overflow, and
infinities. NaNs are checked by quiet-NaN class, not payload/sign identity.

BF16 has fewer significand bits than FP16, so normal-range BF16 values convert
exactly. Meaningful BF16-to-FP16 ties occur at subnormal precision, not around 1.
The overflow midpoint 65520 and largest FP16 65504 are not BF16 inputs; the
nearest BF16 inputs 65280 and 65536 are included instead of invented BF16 ties.

Append fixtures use literal expected V words rather than the conversion oracle
to construct expected cache images. They cover rows 1/2/5/8/9/63/64/65/129/2047/2048,
odd widths 3/255, multiple heads, nonzero past, NaN-poisoned prefix/suffix guards,
and past32767/capacity40960. The largest image needs about 344 MB for initial and
expected K/V together; test it serially. A rejected-overrun fixture checks that
neither plane is mutated.

Selected prompt fixtures check row/head/channel boundaries, 63/64/65 tile tails,
nonzero past, six-to-one GQA, poisoned unused rows, a nonuniform two-score example,
and a negative FP16 minimum subnormal. Logical FP64 softmax is a numerical oracle,
not a bitwise claim about GPU approximate exp2/MMA. Parent must compare candidate
raw and rounded outputs to the non-pipelined control bitwise on admissible finite
inputs, and separately apply the existing numerical budgets to independent
expected outputs. Never compare the candidate to itself.

Append supports IEEE overflow/NaN behavior for conversion fixtures. Prompt's
numerical domain excludes nonfinite represented V, exactly as the control domain
does. Overflow fixtures must not be sent through prompt and reported as finite
attention tests. Range/status validation beyond the existing finite prompt
contract is not implemented by this source-only batch.

Prepared tests total 24: eight arithmetic/cache/prompt tests, two ABI declaration
tests, and 14 host format tests. None ran. Parent should register the private
reference using the existing explicit `#[path]` convention, run serial host tests
and Clippy, compile PTX, inspect exact entry resources, and then qualify all
required memory/synchronization/race cases before admission. Miri cannot execute
the NVPTX inline assembly; device sanitizers remain required.

## Diagnostics and static review

`lsp_diagnostics` was called on every new Rust file after creation and after
substantive changes. Each returned only an `unlinked-file` hint because these
files are intentionally unregistered. That is not a successful type check.
The Markdown file returned `No LSP server configured for extension: .md`.
No tool installation or analyzer configuration change was attempted. Formatting
was written manually; a formatter was not run under the search-only shell limit.

Source searches confirmed no staged conversion in the candidate prompt and
retained both `mma_bf16` QK and `mma_f16` PV calls. ABI declaration order was
reviewed against both originals. Source-only safety review covered lane-owned
append indices, odd-width tails, same-stream ordering, 16-byte shared-copy
alignment, barrier publication, optional raw output, and fresh-cache format
requirements. Runtime evidence remains NOT RUN.

Every file is below 1000 lines; new Rust files are also below 250 nonblank,
non-comment lines. Functions remain short; the nine-argument entry functions
are deliberately retained because the ABI is frozen. Numeric `as` casts occur
only in bounded device indexing/unroll constants copied from the control shape;
host parsing and the independent oracle use checked or lossless conversions.
No arithmetic reassociation, BF16 PV mode, shared helper change, fallback, or
default promotion is included.

The parent integration stop condition is explicit: ordinary generation, verify,
graph replay, and native/BF16 draft remain rejected for FP16 V until compatible
readers and writers cover every reachable path. A prompt-only operator experiment
can be wired separately without granting those modes admission.

## Parent integration status, 2026-10-13

The closed format inventory now includes compressed-v2 readers and experimental
BF16 Q-cache readers. `ResidentState` retains the immutable checked format, clones
it on fork, and compares format and KV encoding before recovery copies. Generic,
resident, native-draft, and BF16-draft construction reject FP16 continuation
before CUDA state or scratch allocation. The BF16 fallback draft explicitly keeps
BF16 encoding independent of a global target FP8 selection.

`StreamForward` compares its format with the session before beginning the cursor
transaction, uploading tokens, or enqueuing work. Resident append, plain prompt,
split, staged, and stream prompt resolvers bind through the typed admitted
reader/writer list. The existing stream pipeline-on selection and BF16 default
remain unchanged. Released `attention_kv_append_v_fp16` and
`attention_prompt_v_fp16` are registered for prompt-only experiments.

The [assembly inventory prompt-only section](../asm-inventory.md#prompt-only-fp16-v-experiment)
and independent [FP16 V reference](../../reference/attention_v_fp16.rs) record the
existing entries and oracle. These registrations and source checks are not
qualification evidence.

All new V integration Cargo, native/PTX, GPU, operator, sanitizer, quality, and
performance checks are NOTRUN at this handoff. The existing 588-host-test and
four-codegen native1073+42 receipts predate this V integration and do not qualify
it. Source registration and LSP are not compilation. No full-session FP16
generation has been run, and FP16 V has not been promoted as a default.
