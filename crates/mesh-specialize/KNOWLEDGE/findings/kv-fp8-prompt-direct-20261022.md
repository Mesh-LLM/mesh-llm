# Direct FP8 tiled prompt attention

Candidate on HEAD `ac0e28033`, which includes L1/L2/L4 commits `c9c30bae4`,
`a25047798`, and `ebb488ba0`. Default selection remains unchanged.

`MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=off|on` is process-fixed, default off,
and rejects empty, unknown and non-Unicode input. `on` requires FP8 KV and
the NInfer tiled prompt schedule with its pipeline enabled. Rows 9..=2048
use `attention_prompt_tiled_fp8`; rows 1..=8 keep their existing path.
The prompt-attention report includes selection and a host-enqueue dispatch
counter under `kv_fp8_prompt_direct`.

## Mechanism and arithmetic

The existing append writes BF16 scratch, then the existing encode writes the
new K/V rows into persistent E4M3FN code and FP16 scale planes. The selected
prompt path skips both full-prefix scratch decodes. Its 128-thread, 64x64x256
kernel decodes each visible 64-key tile directly into the same XOR-swizzled
shared memory. Each code times represented FP16 scale uses explicit FP32 RNE
multiply then BF16 RNE, exactly the scratch codec's semantics. This includes
the new chunk's rows. Tail rows are zero-filled without reading poisoned state.

Each thread stages the same 16-byte V chunks it converts to FP16, avoiding an
extra inter-thread publication requirement before conversion. Q staging, QK,
softmax, FP16 V conversion, PV and epilogue use the BF16 tiled control's
unchanged helpers and operation sequence. Arithmetic class is EXACT by design;
GPU bit identity remains unqualified until the operator check runs.

Expected benefit is removal of two whole-live-prefix decode launches and their
BF16 global writes and rereads per attention layer per prompt chunk. This does
not remove the scratch allocation or append/encode work. Repeated tile-local
decode and scalar loads may offset the bandwidth savings; no speedup is claimed.

## Qualification

Run `cargo run -p xtask -- specialize kv-fp8-prompt-direct-check --ptx
target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx
--device 0 --output /tmp/l6-operator.json` on Carrack. The output path must be new.
The check covers rows 64/512/2048 crossed with past 0/2048/30719, plus
9/65/513-row tails. All BF16 and raw output bits must match decode-then-tiled.
The independent FP64 oracle checks every query row, head and channel using the
existing prompt-attention tolerance. Signed zeros, varying row scales, small
and wide values, poisoned capacity tails, output guards, null raw output and
repeat determinism are included. Output is re-poisoned between control and
candidate so an unwritten output cannot pass by retaining the control.

AB/BA event timing compares both prefix decode kernels plus tiled attention
against direct attention, at 8192/32767 keys for all three chunk sizes. Both
exclude encode, which is unchanged. Synthetic timing is not model throughput.
Full FP64 qualification is intentionally expensive; use a release xtask build.

Model qualification pairs fresh processes with only this flag changed, FP8 KV,
MTP4, 2048-row prefill chunks and 8K/32K prompts. Require selected=true,
dispatch_count>0, equal generated IDs, no prompt prefix decode enqueues, and
paired prefill/full-request timings. Keep other lane selectors fixed.

GPU operator execution, timings, sanitizers, model identity and model performance
are NOTRUN in this lane because the shared brief forbids GPU and SSH use.
Local test, clippy and PTX receipts are recorded in the external `lanes/L6.md`.


## Carrack result, 2026-10-22: NEGATIVE, keep default off

Run root `~/dev/mesh/worktrees/batch-l6-20261022-0d5971458` (source `0d5971458`, RTX 5090).
Base stack for both arms: FP8 KV with session reuse, FP8-KV verify MMA, down-add and FP8 SwiGLU all on.

- Selection: dispatched only when ON (`run/selection.json`).
- Identity: tokens are bit-identical to OFF in the cells measured so far, consistent with EXACT.
- Operator check: the first run hit the 1800 s timeout in the host FP64 oracle (single thread,
  every row of the 2048-row x 30719-past case). The GPU work had finished. `c5f7acce5` samples
  114 of the 2048 rows for that case while keeping full coverage at <= 512 rows. Every output bit
  is still compared with the scratch control. The rerun result is recorded below when available.
- Prefill, MTP4 FP8 8K, two repetitions per arm: OFF 644.9 / 641.3 ms, ON 836.1 / 837.1 ms
  (+30%). Decode is unchanged (163.6 tok/s). Full request rises about 193 ms.

Cause: the kernel decodes every K/V tile again inside each 64-row query tile. A 2048-row chunk
has 32 query tiles, so the live prefix is decoded 32 times per layer. The scratch path decodes it
once per layer per chunk, and the tiled kernel then reads BF16. The tile-local scalar decode costs
more than the scratch write and reread it removes.

Next design: decode each K/V tile once and share it across query tiles (a key-major persistent CTA
that walks query tiles). An incremental scratch decode, where each chunk decodes only newly appended
rows, would need a BF16 scratch per attention layer instead of the one shared scratch. At capacity
40960 that is 16 layers x 2 x 40960 x 4 x 256 x 2 B, about 2.7 GB, which defeats FP8 KV's memory
purpose, so it is not pursued.
