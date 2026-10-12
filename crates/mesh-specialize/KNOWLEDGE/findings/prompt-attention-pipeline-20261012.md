# Software-pipelined prompt attention

Status: Default since the commit after bb1703412 (`MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE=off` restores `attention_prompt_bf16`).
Model target: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0), SM120a. ptxas: 236 registers, 0 spill.
Evidence: `KNOWLEDGE/evidence/prompt-attention-pipeline-20261012/` (w30, `/tmp/w30.sh`).

The 8K prefill spends ~112 ms in `attention_prompt_bf16` (1.75 ms/launch average, grid `[32,24]`, block 128). NInfer
d44ab584 `tiled_mma.cuh` (Tiled64) uses the same 64x64 tile, 128 threads and shared size, so the gap is scheduling.
`attention_prompt_bf16_pipelined` (`kernels/nvptx/attention_prompt_pipelined.rs`) changes the schedule only.

## Kernel

- Entry `attention_prompt_bf16_pipelined`; same arguments, grid `[ceil(rows/64),24,1]`, block 128.
- Dynamic shared 98,304 B (Q 32 KiB, K 32 KiB, V 32 KiB). K stays single-buffered: the freed K tile is refilled
  right after QK, so a second K buffer (and the 131 KiB it would need) is not required.

## Schedule change, per key block `kb`

| Step | `attention_prompt_bf16` | pipelined |
| --- | --- | --- |
| 1 | wait K(kb), barrier | same |
| 2 | issue V(kb) | same |
| 3 | QK | QK |
| 4 | softmax | wait V(kb), convert V to FP16 |
| 5 | wait V(kb), convert V | barrier |
| 6 | barrier | issue K(kb+1) |
| 7 | issue K(kb+1) | softmax |
| 8 | PV | PV |

K(kb+1) now overlaps softmax and PV instead of PV alone. The convert barrier stays (the BF16->FP16 pass is in
shared memory), but it sits before the prefetch, so the prefetch is never blocked behind it. Softmax is
register-only, so moving it after the barrier cannot change a value.

Other differences:
- Full tiles: key blocks `kb < n_full = (past + q0 + 1) / 64` (zero when `q0 + 64 > rows`) run `block_step::<true>`,
  with no masking compare/select and no `score > -inf` test in the probability. This is the base kernel's per-block
  `full` predicate hoisted to a loop split. Remaining blocks run `block_step::<false>`.
- ldmatrix addressing: four swizzled lane bases per operand (`lo = k_step & 3`); `(k_step >> 2) * 128` and the
  key/dim tile offsets are asm immediates (`[reg + imm]`). Row XOR touches bits 4..6 and `hi * 128` bits 7..8, so
  the sum equals the base kernel's `base + ((ck | chunk) ^ row)`.
- The first transposed V fragment is loaded before softmax.

## Bit-identity argument

Unchanged: MMA order (k-step outer, key tile inner for QK; K outer, N inner for PV), operands, online-softmax
formula (`exp2(fma(s, scale_l2, -m*scale_l2))`), P packing, row-sum fold, BF16->FP16 V rounding, epilogue and raw-plane
skip. Reordered only: cp.async issue/wait points, softmax versus the V wait/barrier, and address arithmetic that
yields the same shared bytes. Masking is removed only where the base kernel already skipped it, and not at all
on diagonal or partial-row tiles. Expectation: output tokens and BF16 output bits identical to `attention_prompt_bf16`.
Not yet shown.

## Next

1. Build the PTX; confirm no `.local` depot and check register count versus the base kernel.
2. Compare BF16 output bytes against `attention_prompt_bf16` on the synthetic trial and a chunked pg19-8k run.
3. Measure per-launch time and end-to-end prefill with the switch `on`, then decide whether to promote.

## Measured (w30, 2026-10-12, 2 reps per arm, token md5 identical)

| Case | default | pipelined | Change | md5 |
| --- | --- | --- | --- | --- |
| prefill pg19-512 | 11,058 | 11,075 | +0.15% | e5ae2afa |
| prefill story-128 | 3,908 | 3,910 | +0.05% | 83ec6843 |
| chunked wiki-2k | ~12,285 | ~12,333 | +0.4% | f5bed0c4 |
| chunked pg19-8k | ~10,868 | ~10,985 | +1.1% | 81a4a05a |

The gain grows with context because only attention changes. It recovers about 8 ms of the ~112 ms the 8K prompt
spends in attention, so most of the 8K attention gap to NInfer remains (NInfer also keeps V in FP16 globally and skips
the in-shared BF16->FP16 pass).
