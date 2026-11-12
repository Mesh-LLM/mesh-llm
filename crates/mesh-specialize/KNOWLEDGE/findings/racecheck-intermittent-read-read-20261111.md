# Intermittent racecheck read/read report on fp8_gemm_tail_partial_producer (2026-11-11)

Status: classified as an intermittent compute-sanitizer report. It was not waived. The partition is re-collected in full.

Host: Carrack RTX 5090, driver 620.70.06, compute-sanitizer 2026.3.0 (build 38855100), CUDA 13.4.3. The product is the
coherent C1 xtask e637d1d8 with PTX 90182bee.

The C1 bf16/off family collection `coherent-race-family-bf16-off-galaxy-20261111-v6` stopped at family 45/156. The
window `fp8_gemm_tail_partial_producer-s628-c66` reported:

```
Error: Race reported between Read access at fp8_gemm_tail_partial_producer+0x2f90
    and Read access at fp8_gemm_tail_partial_producer+0x2f90 [1 hazards]
RACECHECK SUMMARY: 31643 hazards displayed (1 error, 0 warnings)
```

The folded-coverage contract rejected the row (`actual_sanitizer_diagnostic`). That is correct, because the contract
admits no sanitizer diagnostic line.

Evidence that it is intermittent:

| Run | Driver | Result |
|---|---|---|
| bf16/off family v4 (2026-11-08) | 615.78.08 | 0 errors, 31642 displayed |
| bf16/off family v5 (2026-11-10) | 620.70.06 | 0 errors, 31642 displayed |
| bf16/off family v6 (2026-11-11) | 620.70.06 | 1 error (read/read, same PC) |
| Exact v6 command, three reruns (`gemm-tail-racecheck-repro-galaxy-20261111-v1-run1..3`) | 620.70.06 | 0 errors each, 31642 displayed |

A read/read pair at the same instruction is not a data race. Racecheck reports hazards that involve a write, so the
report is not a valid race even on its face. The kernel and its inputs are byte-identical across all six runs.

Decision: the validators and waivers are unchanged. The v6 root is kept as evidence. bf16/off is re-collected in full
into `-v6b` roots by `c1-family-launch-v6b.sh`. If the report recurs on that window, treat it as a real defect and
analyse the kernel's shared-memory accesses at +0x2f90 before any further rerun.

## Recurrence on `-v6b` (2026-11-11 07:33)

`coherent-race-family-bf16-off-galaxy-20261111-v6b` stopped at family 37/156. A different window of the same kernel,
`fp8_gemm_tail_partial_producer-s3-c74`, reported `Race reported between Read access at +0x26f0 and Read access at
+0x26f0 [1 hazards]`.

SASS of both reported PCs, from the traced `sass.log` (byte-identical to 11-06, offline ptxas 13.4):

| PC | Instruction |
|---|---|
| +0x26f0 | `LDSM.16.M88.2 R122, [R164+0x5c00]` |
| +0x2f90 | `LDSM.16.M88.2 R2, [R165+0x1c00]` |

Both are `ldmatrix` shared-memory loads, and each report pairs the same load with itself. Read/read pairs are not data
races. The PTX contract for `ldmatrix` is a collective warp read, and the tool reports no write in either pair. A
read/read report that recurs on two different windows of one kernel, with no write involved, points to a racecheck
false positive on `ldmatrix`. It does not point to a kernel hazard. The kernel and its PTX are unchanged since they
passed racecheck on 11-06/11-08.

Racecheck still has to show zero hazards: the C1 contract admits no diagnostic, and this finding does not waive one.
Each failed root is kept. A failed window is retried only into a new root.
