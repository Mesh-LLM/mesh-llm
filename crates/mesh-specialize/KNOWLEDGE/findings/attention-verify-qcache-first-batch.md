# BF16 verify shared-query candidate, first source batch

Status: source implementation only, private and default-unselected. Item17 remains
OPEN. No registration, dispatch, existing helper, reference, manifest, inventory,
PLAN, index, teacher/norm, or evidence-archive changes belong to this batch.

Date: 2026-10-13. Workspace: `ninfer-direct-runtime`. This is an uncommitted owned
overlay, not a revision-qualified artifact. The continuation ledger's historical
checkpoint is `20315d79ba8bc74f1f7d35049638247335ff9e03`; that is not asserted to be
the current HEAD. GPU, architecture, driver, clocks, PTX compiler, binary identity,
and measured register/spill/occupancy/speed results: **NOTRUN**. No GPU or Cargo
slot was consumed. No numerical identity, safety, quality, gain, or promotion claim.

## Frozen entry and launch contracts

New entries are `attention_split_fine_bf16_v2_qcache` and
`attention_split_fine_bf16_v2_qcache_position`. Each is `unsafe extern "ptx-kernel"`,
unmangled, and keeps its corresponding existing BF16 v2 12-argument ABI:

```text
value: q:*const u16, k:*const u16, v:*const u16, partial:*mut f32,
       rows:u32, query_heads:u32, kv_heads:u32, width:u32,
       past:u32, capacity:u32, split_slots:u32, scale:f32
position: q:*const u16, k:*const u16, v:*const u16, partial:*mut f32,
          position:*const u32, rows:u32, query_heads:u32, kv_heads:u32,
          width:u32, capacity:u32, split_slots:u32, scale:f32
```

Device admission requires rows2..8, Q24/KV4/D256, positive past,
capacity1..262144, past+rows<=capacity, finite positive scale, BF16 bases aligned16,
slots1..512 and slots>=min(85,ceil((past+rows)/16)). Invalid admission returns without
writes; this is not a host error-reporting mechanism. The host must reject first.
Initial host selection additionally requires past>=4096. Past4095 is a device
boundary fixture, not an initial selectable host workload. Equality
past+rows==capacity is valid; one element beyond capacity must reject.

Grid `[4,slots,1]`, block `[192,1,1]`, static shared0, dynamic shared **73728** (see Integration). Initial fixed-capacity
qualification is capacity40960, slots85. Actual partition remains32-key tiles:
tiles=ceil((past+rows)/32), active=min(tiles,slots), split s owns tiles
`[tiles*s/active, tiles*(s+1)/active)`. No cap or tile-size increase.
Partial FP32 layout stays `[row,24,slots,258]`, record `[max,sum,acc[256]]`.
Inactive CTAs write every field as `[-inf,+0,+0...]` without reading Q/K/V.
The unchanged `attention_split_reduce_bf16` consumes all slots on the same stream,
grid `[rows*24,1,1]`, block `[256,1,1]`, dynamic0.

## Storage and lifetime

Exact dynamic window is **73728 bytes**, aligned16 (`.extern .shared`; superseded the static form). K0 `[32,256]` BF16
occupies0..16384, K1 16384..32768, V32768..49152. Their layouts stay unchanged:
K chunk column XOR row&7, linear V. Q starts49152 and reserves24576 bytes for
maximum `[8,6,256]` BF16. Only `[rows,6,256]` is initialized/read.

Active CTA stages query chunks with `cp.async.cg.shared.global`16. Chunk t is owned
by thread t%192, traversed at stride192. Logical row=t/192, local=t%192,
local query head=local/32, dimension=8*(local%32). Global Q element index is
`(row*24+kv_head*6+local/32)*256+(local%32)*8`; shared address is
`base+49152+t*16`. Thus each live raw BF16 bit copies once per CTA, not once per
key tile. No Q conversion or arithmetic occurs during staging.

Q copies join the initial K0 async group. All192 threads commit, wait_group0,
then bar.sync0 before any Q/K consumption. The last live Q chunk ends no later
than73728. Q is immutable until CTA exit. Scores read
`qbuf+(row*6+warp)*512+chunk*16`, unpack low/high halves in the original order,
then run ascending chunk0..31 and dimension0..7 FP32 FMA.

All softmax updates, exp2 approximation, scale multiplication, lane-local
denominator and final butterfly sum, PV key order, accumulator rescale, tails,
partial stores, and two barriers per tile remain the v2 schedule. V and next K
are issued before current QK. The first tile barrier publishes V/next K; the
second releases V and the alternate K after all consumers. Future K/V capacity
is never fetched: terminal tile chunks above past+rows zero-fill. Causally masked
keys below that total are initialized data, not permitted poison.

Q/K/V must stay live and immutable, partial disjoint/aligned/live through stream
completion and reduction. Position is an aligned initialized live u32, written
earlier on the same stream and immutable during launch. Every graph replay must
meet the same interval, row, slot and host-regime requirements. Stable addresses
and prior producers remain the parent's responsibility; source does not qualify
graph replay or owner-drop/drain behavior.

## Independent reference and prepared tests

`reference/attention_verify_qcache.rs` uses the complete logical FP64 oracle in
`attention_online_reference`, independent of candidate lanes/tiles/PTX. It reuses
unchanged v2 comparison gates: component absolute5e-6 plus relative3e-5*visible
V bound, raw per-row/head relative L2<=1e-3, and BF16 exactly RNE(raw). The L2 gate
is not applied to BF16 quantization error.

Children separate logical query-address enumeration, FP64 logical partials,
mapping/admission tests, and arithmetic tests. Prepared tests cover all Q bits,
including sign bits and signed zero, unique192-thread chunk ownership,
GQA selection, signed nonuniform Q/K/V, causal/tile tails, poisoned inactive
capacity, every neutral field, replayed query chunks, reversed/out-of-capacity
intervals, position mismatch, malformed extents, alignment, scale and row bounds.
Tests derive expectations from logical coordinates, hand-computed uniform means,
and complete FP64 attention, never device source or candidate helpers.

Admission/partition matrix enumerates rows2/3/4/5/8 x past4095/4096/8191/8192/32767,
both Value and DeviceSnapshot forms, capacity40960 and slots85. It checks exact
capacity success and one-short rejection, insufficient slots rejection and full
contiguous32-key coverage. Actual GPU eager and position entries over that matrix
remain **NOTRUN**. DeviceSnapshot is a CPU contract fixture, not a GPU pointer test.

Exact-control GPU comparison against current BF16 v2 is still required. CPU
references cannot certify inline PTX, barriers, code generation, async publication,
hardware approximation, register behavior, or exact output bits. Parent must retain
raw partials and reducer FP32/BF16 comparisons, two poison fills, eager/replay runs
and unfiltered memcheck/synccheck/racecheck before safety/identity claims. Long
quality and paired full-request MTP4 evidence remain separate gates.

## Complete inline-PTX inventory for parent integration

All private inline assembly is in `kernels/nvptx/attention_verify_qcache/memory.rs`.
No private global_asm is added. Inventory below includes every reachable reused
helper site; unrelated prompt tensor-core/dynamic-window helpers are not called.

| Site | Instructions | Classification and reference |
| --- | --- | --- |
| private memory::shared_base | `.extern .shared .align16 .b8 attention_verify_qcache_shared[]` (global_asm), `mov.u32` | New symbol/resource; launch passes 73728 dynamic bytes after `set_max_dynamic_shared(73728)` |
| private memory::load_shared_v4 | `ld.shared.v4.b32` | Re-expressed v2 site; now also Q; independent mapping/bits tests |
| private memory::shuffle_xor | `shfl.sync.bfly.b32`, full mask | Re-expressed v2 warp-max site; unchanged order16/8/4/2/1 |
| private memory::shuffle_index | `shfl.sync.idx.b32`, full mask | Re-expressed v2 PV broadcast; unchanged ascending key order |
| ops::copy_16 | `cvta.to.global.u64`, `cp.async.cg.shared.global ...16` | Existing site reused for K/V and new Q staging; mapping oracle |
| ops::commit | `cp.async.commit_group` | Existing initial and per-tile groups |
| ops::wait_all | `cp.async.wait_group 0` | Existing initial and per-tile completion |
| ops::store_zero_16 | `st.shared.v4.b32` | Existing K/V terminal-tail zeros; poison/tail oracle |
| ops::fma | `fma.rn.f32` | Existing QK and PV order; complete FP64 oracle/control required |
| ops::max | `max.f32` | Existing warp maximum; FP64 stable-softmax oracle |
| ops::exp2 | `ex2.approx.f32` | Existing alpha/probability approximation; unchanged budgets |
| math::coordinates | three `mov.u32` from tid.x/ctaid.x/ctaid.y | Existing CTA/lane ownership; mapping/partition oracle |
| math::barrier | `bar.sync 0` | Existing converged initial/tile boundaries; GPU tools required |
| math::warp_sum | `shfl.sync.bfly.b32` | Existing denominator order16/8/4/2/1; FP64 partial oracle |
| unchanged reducer math::exp | `ex2.approx.f32` | Existing cross-slot merge; complete FP64 oracle |
| unchanged reducer math::divide | `div.rn.f32` | Existing final normalization; unchanged budgets |
| unchanged reducer math::round_bf16 | `cvt.rn.bf16.f32` | Existing RNE output; exact RNE(raw) gate |

Global Q vector reads from v2::scores are removed in this private candidate.
Global input/position reads, scalar stores and ordinary arithmetic emitted by the
compiler are not inline-PTX sites; emitted PTX/SASS inspection remains NOTRUN.
Parent owns eventual `asm-inventory.md` edits; this private inventory is the handoff.

## Source validation and selection boundary

Ran source-only `rustfmt --edition 2024` on the two new roots, recursively formatting
their children. All nine Rust files are below250 total lines, therefore below250
pure LOC and1000 lines. Ran `lsp_diagnostics` for all new Rust files. rust-analyzer
reports only `unlinked-file` hints because registration is prohibited. This is
not a type-check pass. Rust tests, Cargo check/Clippy, NVPTX compilation/JIT, Miri,
GPU comparisons, sanitizers, long quality and performance are **NOTRUN**.

## Integration (2026-10-15, host-only, GPU NOTRUN)

Static `.shared` of 73728 B exceeds the 48 KiB static limit, so the window is now
dynamic: `memory.rs` declares `.extern .shared`, and the host launches with
`Enqueue::launch_shared(.., 73728, ..)` after `Function::set_max_dynamic_shared(73728)`
on both entries (fails closed if the device refuses). Opt-in selector
`MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE=off|on` (`src/kernels/verify_attention_qcache.rs`),
default off, process-fixed, unknown values (including "", "ON", "1") rejected. `on`
requires BF16 KV, fine schedule, v2 verify kernel and split-decode attention, else a
startup error. Dispatch is qcache only for rows 2..=8 and past>=4096 (host
`ensure_launch` re-checks the device admission; the kernel's silent no-op is never
relied on). Graph mode: the position graph is captured with the qcache entry, so a
forward with past<4096 is not replayed and runs eagerly on v2; only past>=4096 replays.
`split_attention.report()` shows `verify_attention_kernel = "v2_qcache"`. The default
(off) path is unchanged.

The tradeoff is repeated uniform global Q reads versus one CTA Q copy plus72KiB
dynamic shared window instead of48KiB static. Even two-row launches reserve the full
72KiB. This can reduce resident CTAs and latency hiding, increase shared loads,
or lose against an already L1-resident Q path. Register counts, spills, occupancy,
GPU memory-resource support and speed must be measured; source bytes are not
hardware occupancy evidence. The dynamic opt-in attribute needs the device's
maximum opt-in shared per block >= 73728; `set_max_dynamic_shared` failing is a startup error.

Preserve historical negative evidence: verify caps340/512 slowed rounds and changed
merge/acceptance, so cap85 remains. Two-stage prefill never beat the paired default;
four-stage was0.4..0.5% slower; warp-specialized A4 was19% slower with register-cap
spills. None of those archives or findings changed, and none proves this candidate
will improve full-request MTP4. Existing v2 gains already belong to the baseline.

Durable rule: staging Q is a separately selectable memory-schedule hypothesis.
Prepared source and independent test cases authorize no default change.
