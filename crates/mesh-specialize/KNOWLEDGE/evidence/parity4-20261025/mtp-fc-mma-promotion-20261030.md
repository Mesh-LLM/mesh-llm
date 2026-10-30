# MTP draft FC tiled Q8 MMA: promotion evidence (2026-10-30)

Candidate: `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=mma` (`native_mtp_q8_fc_mma`, 64 channels x 128
tokens x K64 tile, scaled-BF16 mma.sync, matching NInfer's `q8_a16_mma_kernel` R64T128 FC for
draft prompt prefill). Default after this commit: `mma`; `window` keeps the C4/C8 five-row
window entries as the explicit control. Rows <= 48 keep C4/C8. Arithmetic: CHANGED.

## Performance (Carrack GPU0, 7 alternating pairs, 2 outputs; `/data/parity4-evidence-20261025/mtpfc-20261029`)

| KV | Prompt | draft prefill off -> on (median) |
|---|---|---|
| BF16 | 2048 | 7.69 -> 3.27 ms |
| BF16 | 8192 | 29.66 -> 11.08 ms |
| FP8 | 2048 | 7.80 -> 3.30 ms |
| FP8 | 8192 | 29.76 -> 11.16 ms |

First generated IDs identical in 30/30 identity checks. MTP4 256-output pairs: rounds 98 vs 97
(BF16), 89 vs 89 (FP8); decode tok/s 144.9 vs 146.4, 168.9 vs 168.9. Operator check (independent
logical FC FP64 reference, T2048/T1/T2047) passed.

## Quality

Target NLL scoring does not execute the MTP draft: the 512 verify/decode NLL is identical to the
current default (0.000 pp, `/data/parity4-evidence-20261025/mtpfc-nll-20261030`); larger windows
were stopped as uninformative. The draft FC's quality contract is acceptance neutrality (above).

## Safety (`/data/parity4-evidence-20261025/mtpfc-san-20261030`)

synccheck and racecheck (filtered to `native_mtp_q8` kernels) clean with graphs on and off;
memcheck clean eager. One graph-memcheck boundary trial reported a target layer-62 GDN state
mismatch with 0 sanitizer errors. Diagnosis (`.omo/notes/mtpfc-memcheck-diag.md`): the
mismatch is at boundary 0 (target chunk 0) before any `native_mtp*` launch (1082 kernels, none
MTP); the FC writes its own buffer; a CPU replay of its address arithmetic at
T=1/49/128/2047/2048 shows 0 out-of-range stores and one writer per element; 15/16 trials are
identical. This is a pre-existing nondeterminism in target GDN prefill under memcheck, tracked
separately (`parity-gdnrepro`).

Host gates: cargo fmt --all --check, mesh-specialize lib tests (1832 passed), clippy
-p mesh-specialize -p xtask --all-targets -D warnings.
