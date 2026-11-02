# read_chain initcheck finding (2026-10-30)

Base: HEAD `2094d80696a215f100433834fcff2a945f51d7a7`. Helper ran no GPU work. Cargo ran only in
`RT/helper-readchain` (fresh `git archive` of HEAD plus `readchain.patch`) and
`RT/helper-readchain-head` (same archive, unpatched), under `/tmp/mesh-specialize-build.lock`.

## Finding

Evidence: `/data/parity4-evidence-20261025/gdn-glitch-repro-20261030/initcheck-fc-{off,mma}.log`.
Each log has 26 errors. Every error is a host-API `cuMemcpyDtoH` from `Model::read_chain`. All of
them hit the same allocation base `...da00`. 24 are 96-byte reads (count 3). Each of those reads
reports three uninitialized offsets: `da00`, `da20` and `da40`, which are slot bases 0, 1 and 2
(32-byte stride). Two are 32-byte reads (count 1) that report `da00`. The case still passed.

Sanitizer reports one address per 32-byte region it flags, so each report points at a slot and
does not pinpoint a lane. The slot layout (`device_tokens.rs:38-48`) is:

| bytes | lane | writer |
|---|---|---|
| 0..16 | greedy record (row, status, nonfinite position, BF16 bits) | `greedy_bf16_finish` (`kernels/nvptx/greedy_bf16.rs:339-342`) |
| 16..20 | target id | `native_mtp_proposal_token` (`kernels/nvptx/native_mtp_proposal_token.rs:64`) |
| 20..24 | flag | `native_mtp_proposal_token` (`:65`) |
| 24..32 | reserved padding | nothing |

`TokenChain::new` (`src/kernels/cuda/resident_native_mtp_forward/device_tokens.rs:119-123`)
allocates `capacity * 32` bytes with `Buffer::new`. That is a raw `cuMemAlloc_v2` or a pool reuse,
and neither initializes the memory. `TokenChain::read` (`:149-154`) downloads the contiguous
prefix `count * 32` bytes, padding included. So bytes 24..32 of every slot are never written by
any kernel, but every round copies them to the host. That is the uninitialized cudaMemcpy source.

The other half of the hypothesis is ruled out. The host does not read past what the device
produced: `read_chain` (`.../device_tokens/routing.rs:202-213`) calls
`progress.validate_read(count)` (`.../device_tokens/progress.rs:104-112`), which requires
`count == produced`. Slots `0..produced` were all routed and completed in this generation, so
their record, id and flag lanes are written. This matches the per-round counts: depth 4 with
`HostSeedDeviceSuffix` reads `depth - 1 = 3` suffix slots (the 96-byte reads); the two 32-byte
reads are single-slot reads (count 1), one per boundary-check arm (run, skip). In every report, the offsets are the slot bases of exactly the
slots read, never a slot past `count`.

## Can it affect outputs?

No. `decode_proposals` (`device_tokens.rs:241-283`) reads only record words at offsets 0..16
(`:254-256`), the flag at 20 (`:261`) and the id at 16 (`:266`). The reserved bytes 24..32 never
reach `word()`, so no token ID, acceptance decision, flag check or embedding route depends on
them. The existing unit test `ignores_reserved_bytes_and_unused_poisoned_slots_in_a_short_prefix`
(`device_tokens.rs`, tests module) already pins this: junk `0xdeadbeef` in the reserved words and
`0xff` in unused slots decode to the same IDs. The device side never reads them either.
`native_mtp_proposal_token` reads only the record. The embedding route reads the id lane (`slot.id`
from `ChainRoutes::recursive_addresses` / `RouteReset::install`). So this finding is sanitizer
hygiene, not a correctness bug. It is also unrelated to the boundary-0 GDN glitch that the repro
targeted: it appears identically with MTP FC on and off, and in passing runs.

## Fix (readchain.patch, 1 file, +7/-2)

Zero the chain allocation once at construction in `TokenChain::new`, using the existing
`Buffer::zero_at` (`cuMemsetD8_v2`, legacy stream), then `synchronize`. This option fits the
contract:

- There is no compute change. Kernels and decode are untouched, and the decoded lanes are always
  overwritten before they are read, so generated IDs cannot change.
- It is graph-safe. `TokenChain::new` runs outside capture: `zero_at` and `synchronize` call
  `ensure_driver_operation_allowed` and would fail loudly under capture. Chains are created at
  request/session setup (`stream_forward/speculation/decode.rs:276-282`) and in the draft-graph
  checks (`native_draft_graph/check.rs:100-101`, `check/single_launch.rs:19-20`), not per round.
  Captured graphs only write record/id/flag lanes, and they never touch the padding.
- Pool reuse is covered. A pooled pointer can come back holding stale data, but zeroing at every
  `new` makes the padding defined in both the fresh and the reused case.
- The synchronize orders the memset before draft work on non-default streams that may write slot
  lanes. It runs once per request, so the cost is negligible.

I rejected the alternative of reading only the written lanes. That would mean 3 to 4 separate
downloads per slot (or a strided copy) every round. It adds a per-round host cost and changes the
read shape for no correctness gain.

There's no new unit test. The changed logic is a device memset at allocation, and host-only unit
tests cannot construct a CUDA `Context`. The host-side span logic (`readback_bytes`,
`validate_read`, `decode_proposals` ignoring reserved bytes) is already covered by
`readback_covers_only_the_produced_proposals`,
`ignores_reserved_bytes_and_unused_poisoned_slots_in_a_short_prefix` and the progress tests. The
GPU proof is `readchain-run.sh`.

kb: the knowledge entry is not added here. The parent integrates the patch and should record the
initcheck before/after from `readchain-run.sh` in `KNOWLEDGE/findings` when it commits.

## Gates (CPU, Carrack)

Script: `readchain-gates.sh` (copy at `RT/helper-readchain-gates.sh`). Logs:
`RT/helper-readchain-gates/{fmt,test,clippy,build,ptx}.log` and `status.log`, mirrored to
`.omo/notes/readchain-gates/`. Bundles:

- fixed: `RT/helper-readchain-gates/{xtask,probes.ptx,SHA256SUMS}`
- HEAD control: `RT/helper-readchain-head-bundle/{xtask,probes.ptx,SHA256SUMS}`, built from the
  unpatched archive with the same recipe

Gate results (all exit 0, `helper-readchain-gates.out` ends `EXIT=0`):

| gate | result |
|---|---|
| `cargo fmt --all --check` | PASS (empty log) |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1832 passed, 0 failed, 1 ignored |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (only Cargo manifest warnings, no lint diagnostics) |
| release `cargo build -p xtask` (fixed and HEAD) | PASS |
| NVPTX PTX per `headbundle2.sh` (fixed and HEAD) | PASS |

Fixed bundle SHA256: xtask `20103b3c...98d0c4`, probes.ptx `7334e566...a846c`. HEAD bundle: xtask
`e987360e...43fde8`, probes.ptx `7334e566...a846c`. The PTX is identical, as expected, because
the change is host-only. Both bundles pass `sha256sum -c` with SOURCE_REVISION = HEAD
`2094d80696`. The patched archive contains the `zero_at` line and the HEAD archive does not.

## GPU run (parent queues)

`readchain-run.sh` takes `flock /tmp/mesh-specialize-gpu0.lock` and requires `EVIDENCE_ROOT`. It runs:

1. initcheck on the 2049/2048/40960/16/fresh/depth-4/BF16 boundary case with the FIXED bundle,
   with graph `auto` and graph `off` (`MESH_SPECIALIZE_DECODE_GRAPH`/`VERIFY_GRAPH` set to the case
   graph). Each must have rc 0, 0 errors and a passing case. It also runs one HEAD `auto` control,
   which must still show more than 0 errors with `read_chain` frames.
2. qwen-model-bench BF16 MTP4 pg19-8k 256 outputs, 2 alternating HEAD/FIXED pairs. Each pair must
   have identical `generated_token_ids`, rounds and `accepted_per_round`.

It prints `READCHAIN_RUN_PASS` at the end.

Not verified by me: everything GPU-side. Whether initcheck reaches 0 errors with this patch is
still open. If any other uninitialized source on this path shows up only after this one is gone,
the run will surface it.
