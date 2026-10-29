# Canonical BF16 attention lift receipt

Date: 2026-10-25. Parent checkpoint: all 43 actual operator cases passed both
position ABIs, exact partial/raw/BF16 comparisons, future poison, and independent
oracle bounds. Actual canonical entries each use 47 registers, zero local bytes,
and 49,152 static shared bytes. PTX SHA256 is
`467215bcb3c4dc1dd05601911b5107b339d46637313910862a3ba7515e797372`.
The original worker receipt below describes its source-only handoff. Parent has
since registered, built, and connected the default-off explicit verify role.
Full model, safety, and performance qualification remains open.

Actual synthetic T5 at past 2047 measured 49.788 us canonical versus 42.512 us
current verify and 129.444 us for five serial ordinary queries. This is an exact
arithmetic repair with fewer launches than serial M1, not a speedup over existing
verify. Resource reduction alone does not establish faster requests.

## Mechanism and ordinary policy

The ordinary default in decode_attention_plan.rs resolves BF16 to V2 and freezes
slots=min(ceil(max_length/16),85), normally max_length=capacity. Active splits at
query z are min(ceil((past+z+1)/32),slots). Each split owns tile interval
[floor(ceil(length/32)*split/active),floor(ceil(length/32)*(split+1)/active)).
The appended canonical_dispatch reads %ctaid.z, advances Q by z*24*256 BF16
words and partial by z*24*slots*258 FP32 words, sets past+=z and rows=1, then
calls the existing dispatch. Thus compute::<1>, score FMA order, lane-local
softmax, PV, warp denominator reduction, inactive neutral writes, and merge
all remain ordinary M1. No new arithmetic oracle imitates this partition.
This targets the reported BF16 2047 depth-1/4 failure; no model repair is claimed.
The supplied FP8 8192/256 MTP4 identity result is context, not new evidence here.

## Device ABI and launch

Entries in attention_split_v2.rs:
- attention_split_canonical_bf16_v2
- attention_split_canonical_bf16_v2_position

Value ABI, in order:
q:*const u16, k:*const u16, v:*const u16, partial:*mut f32,
rows:u32, query_heads:u32, kv_heads:u32, width:u32, past:u32,
capacity:u32, split_slots:u32, scale:f32.

Position ABI, in order:
q:*const u16, k:*const u16, v:*const u16, partial:*mut f32,
position:*const u32, rows:u32, query_heads:u32, kv_heads:u32, width:u32,
capacity:u32, split_slots:u32, scale:f32.

Position stores base past and is volatile-read; caller orders updates on the same
stream. T=1..5, Q=[T,24,256] BF16, K/V=[capacity,4,256] BF16, all Q/K/V
16-byte aligned. Partial=[T,24,slots,258] FP32, slots=1..85 frozen from ordinary
session, past+T<=capacity<=262144, scale=1/16 in this operator. Partial grid
[4,slots,T], block [192,1,1], dynamic shared=0, declared static shared=49152.
Workspace=T*24*slots*258*4 bytes; maximum here is 10,526,400 bytes at T=5,85.
Reduce unchanged attention_split_reduce_bf16 with grid [T*24,1,1], block
[256,1,1], shared=0, arguments partial, BF16 output, FP32 raw output, T:u32,
slots:u32. Compact output is [T,24,256]. Serial baseline offsets these three
pointers by query and launches actual attention_split_fine_bf16_v2 with rows=1
and past+z, then unchanged reduce. The current verify timing uses the same old
entry with rows=T and grid.z=1, not a canonicalized baseline.

## Parent integration hooks

1. Add pub mod canonical_bf16_attention in src/kernels.rs beside FP8.
2. Add pub(super) mod canonical_bf16_attention_trial in src/kernels/cuda/mod.rs beside FP8,
   under its existing Linux CUDA module gate.
3. Expose an explicit standalone check operation calling
   kernels::canonical_bf16_attention::check(ptx, device). Proposed CLI name:
   canonical-bf16-attention-check, wired like canonical-fp8-attention-check.
   It is NOT registered or currently invocable as a CLI by this worker.
4. Existing device attention_split_v2 module already owns both new exported
   symbols; include both in any parent-owned entry inventory/check list.
5. No new crate-root oracle module is needed. The trial includes only the new
   fixture module, which imports public crate::attention_v2_reference::{run,
   compare}. That owner already imports the existing complete-dot FP64 oracle.
   No visibility change or duplicate inclusion of an old oracle is required.
6. Add the two entries to parent-owned KNOWLEDGE/asm-inventory.md. The only new
   assembly site is the read-only %ctaid.z coordinate read; all arithmetic and
   shared-memory operations reuse the ordinary source.

## Bounded authored checks

43 cases, not an exhaustive cross product. Twenty-two lengths
1,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,2687,2688,2689,2719,
2720,2721 use T=index%5+1 and frozen slots cycling 1,7,17,84,85. Six additional
T=5,slots=85 cases at past 2686,2687,2688,2718,2719,2720 exercise both sides
of the ordinary 85-split cap without a small-slot cap hiding it. Fifteen cases
cross past 2047,8192,32767 with every T=1..5, slots=85. Capacity includes a
19-row unused suffix. Every case has finite hashed Q/K/V and two future-cache
variants, plus a suffix change strictly after EACH query endpoint.

Both candidate ABIs compare every active and unused FP32 partial word against
actual unchanged serial ordinary GPU launches. Unused records must additionally
be exactly [-infinity,+0,+0...]. Every final BF16 and raw FP32 bit must match.
Every poison endpoint retains all partial/output rows through that endpoint.
The independent reference uses unchanged attention_v2_reference::compare:
raw component bound 5e-6+3e-5*visible-V-bound, per-head raw relative L2<=1e-3,
and exact BF16 RNE(raw). Tolerance is not relaxed. Independent-oracle BF16 bit
identity is not required by that established bound; ordinary GPU identity is.
Host tests cover partition changes, cap, invalid extents, correspondence with
ordinary frozen replay plans, oracle causal invariance, hand-computed uniform V,
and failure of comparison for one changed active/unused/final/raw bit or equal
but nonneutral unused slots. Tests are authored, NOT RUN.

## Resources and timings

The callable run queries actual CUDA FunctionResources for both new entries,
ordinary v2 and unchanged reduce: registers, static shared bytes, local bytes,
max threads per block. No measured register/spill/resource number is claimed.
On the fifteen long/regression cases the trial warms each mode, synchronizes,
records CUDA events around eight partial+reduce repetitions, and reports mean
microseconds for value, position, serial-query ordinary, and current verify
when T>1. Candidate launch count is 2 versus 2*T serial. These are synthetic
operator timings, not model decode/prefill throughput. CPU fixture/oracle work,
allocation, upload, and download are outside events. Hardware counters are NOT
collected. Device/compiler identity and PTX hashes must accompany parent output.

## Validation status and limitations

Source read/audit performed locally on macOS arm64. A host-side arithmetic probe
covered 1350 query/slot combinations with contiguous nonempty tile partitions.
This probe is not Rust compilation or GPU execution. No Cargo slot was assigned.
Cargo check/test/clippy/fmt gates, just no-console-print, NVPTX compilation,
CUDA execution, numerical/bitwise/poison checks, actual resource measurements,
event timings, graph replay, sanitizer memcheck/synccheck/racecheck, and model
identity/quality runs are UNRUN and remain parent-owned. Parent must preserve
old-entry PTX shapes with the normal source/PTX comparison before qualification.
The edit tool auto-formats Rust files; it rewrapped two pre-existing expressions
in stage_tile and State::accumulate, adding trailing call commas. Their arithmetic
and all non-whitespace/non-comma source characters are unchanged, but
this is not byte-for-byte append-only preservation. Parent should restore those
two whitespace-only hunks without formatter hooks before the strict source-shape
gate. No existing declaration, branch, operation, entry name, or ABI was changed.
All new source files remain below 1000 lines. No production activation is present.
