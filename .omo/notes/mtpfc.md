# Draft FC MMA candidate

## Source contract

Pinned NInfer is Carrack `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`,
revision `2c94555b8a74c3feff25df8a50b767c22961e559`.
Paths below are relative to that tree.

- `src/models/qwen3_5/execution/mtp.cpp:78-107,242-267`: the history
  stem concatenates normalized embedding and conditioning hidden state, then
  applies the draft input projection to the complete history chunk.
- `src/ops/linear/projection/q8/shapes/n5120_k10240.cu:29-41`: K=10240,
  output hidden=5120; above 48 tokens selects `launch_q8_a16_mma_r64_t128`.
- `src/ops/linear/kernels/q8/q8_instances.cuh:22-23`: the schedule is
  `Q8A16MmaSchedule<64,128,64,64,16,2,2,PingPong,cg,cg,cg>`.
- `src/ops/linear/kernels/q8/q8_schedule.cuh:60-102`: template arguments
  mean block output channels=64, tokens=128, K=64; warp channels=64,
  tokens=16; two activation stages; minimum two blocks/SM launch hint.
  Eight warps, 256 threads, 4x2 m16n8k16 fragments per warp, four K16
  steps per K64 tile, 160 tiles, 32 FP32 accumulators/thread. Shared bytes
  are 46080: 8192 decoded weights, 32768 double-buffered activations,
  4096 raw codes, 1024 cached scales. Eight scales/row cover four K64 tiles.
- `src/ops/linear/kernels/q8/q8_a16_mma.cuh:110-218`: row-major signed
  i8 weights `[5120,10240]`, FP16 scales `[5120,320]`, one scale/G32;
  BF16 input is token-major `[T,10240]`. Code times FP16-decoded scale is
  multiplied in FP32 and rounded RNE to BF16 **before** MMA.
- Same file `:220-282,302-325`: cp.async prefetch, two activation slots,
  shared XOR swizzle, ping-pong ldmatrix fragments, ascending K16 BF16 MMA
  into FP32 accumulators; no split-K reduction. Linear output stores one
  RNE BF16 `[T,5120]` plane. NInfer calls output channels M and tokens N;
  conventional X times W-transpose GEMM is M=T, N=5120, K=10240.
- `src/ops/linear/common/output.cuh:13-23` confirms token-major indexing
  and `__float2bfloat16_rn`; `common/epilogue.cuh:9-11` is identity.

At T2048, grid `[80,16,1]` launches 1280 CTAs. Our current C8 launches
`[320,410,1]`, 131200 CTAs, in the same one whole-chunk host launch.

## Design and qualification

Implement the NInfer wide arithmetic and tile mapping independently in Rust,
reusing existing BF16 MMA/conversion helpers. This is CHANGED versus C8:
scaled-weight BF16 rounding and a sequential K reduction replace group-scaled
FP32 partials and eight paired split chains. No exactness claim or default flip.
The existing independent FP64 logical Q8 reference remains the operator oracle.
NLL <= +0.1% and acceptance-neutral model qualification remain parent gates.
GPU0 is excluded from this helper; device checks are supplied, not executed.

Build, ptxas and gate results will be recorded below after they finish.

## Host gates

Fresh archive of local HEAD `177e10e8feb4016b37c5d8c97696cc2212a7159b`
at Carrack `parity4-20261025/helper-mtpfc`, overlaid only with owned FC files.
Cargo target `parity4-20261025/tmp/target-mtpfc`, pinned nightly 2026-09-25,
all Cargo commands held `/tmp/mesh-specialize-build.lock`.

- `cargo fmt --all --check`: PASS.
- `just with-lld cargo test -p mesh-specialize --lib`: PASS, 1829 passed,
  zero failed, one existing ignored test.
- `just with-lld cargo check -p mesh-specialize`: PASS.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`:
  PASS. Existing Cargo manifest diagnostics about workspace metadata remain;
  no compiler or Clippy warning was introduced.
- `bash -n` and ShellCheck for both delivered shell scripts: PASS.
- Additional `just no-console-print`: blocked by existing archived evidence
  `KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`
  containing `println!`. Not changed or suppressed. First attempt also found
  AppleDouble sidecars from tar transport; those helper-generated metadata files
  were removed only in the owned remote archive, then the scan was rerun.
  Both failed receipts are retained. This extra gate is not one of the requested
  CPU/PTX completion gates.

Logs are under `.omo/notes/mtpfc-gates/` locally and
`parity4-20261025/helper-mtpfc-gates/` on Carrack.

## PTX gate and delivered runner

PTX build and `ptxas -arch=sm_120a -v --warn-on-spills`: PASS, exit 0.
Candidate resources: **94 registers, 46080 shared bytes, zero stack bytes,
zero spill stores and zero spill loads**. The first recipe invocation failed
because Carrack has the pinned toolchain but no `rustup` executable. The
delivered `mtpfc-ptx.just` uses the exact direct compiler invocation from
`inputs/headbundle2.sh`, including the existing maxnreg postprocessing for
unrelated entries. No register override is added to the FC candidate.

The complete module retains seven pre-existing Rust warnings in
`fp8_a8_prefill_tma_tiles.rs` and `native_mtp_q8_projection/instructions.rs`,
plus ptxas spill warnings for five unrelated attention/verify entries. These
files were not changed. Candidate compilation has no warning or spill.

Artifact SHA256, directory `parity4-20261025/helper-mtpfc-gates`:

```text
d49076d55b35cb4aa6b038b2794db51b27886e003dbc309de83a33affc7181f2  xtask
b53958ab24222cb29e8e079a037fcf67c689a07f1d37362ae160cbf71e15a426  probes.ptx
580cd0e5e803e23e72c0a0d34fc47f7524f6fa284fd939c29aef5c229d4c083b  probes.cubin
```

Parent command, after copying the delivered script to Carrack:

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/mtpfc-UNIQUE \
  bash .omo/notes/mtpfc-run.sh
```

It takes the GPU0 lock first, requires a new evidence directory, runs the
FP64 operator check, then 56 short fresh-process trials: seven AB/BA pairs
for BF16/FP8 at 8192/2048 raw prompt IDs, two output tokens. Four additional
trials form one 256-output MTP4 pair per dtype at 8K. It records target and
draft prefill separately and summed, first IDs, acceptance and ms/round,
verifies actual MMA enqueues, and rejects changed target greedy IDs.
Two-output runs have zero draft proposals and null acceptance by design;
only the 256-output pair measures acceptance. This batch is not an NLL gate.

No CUDA context, GPU command or GPU0 lock was used by this helper. Operator,
sanitizer, NLL, acceptance-neutral and timing results are NOT RUN. Miri cannot
execute NVPTX assembly or CUDA FFI; no Miri proof is claimed. Host coordinate
enumeration verified 8192 unique output positions and complete input tile
coverage, but does not substitute for the queued device check.
