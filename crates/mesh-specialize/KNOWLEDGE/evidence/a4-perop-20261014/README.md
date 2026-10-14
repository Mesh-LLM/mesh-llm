# A4 prefill per-op comparison — 2026-10-14

This evidence qualifies item 5 in
[`optimization-continuation-20261013.md`](../../optimization-continuation-20261013.md).
The corresponding staged-source candidate findings are
[`a4-swiglu-pair-columns-first-batch.md`](../../findings/a4-swiglu-pair-columns-first-batch.md)
and
[`a4-linear-add-pair-columns-first-batch.md`](../../findings/a4-linear-add-pair-columns-first-batch.md).

## Method and provenance

Measurements used Nsight Systems 2024.6.2 on GPU 0. NInfer was revision
`d44ab584`; the local V bundle was built from xtask revision `16dc5aad…`, with
PTX `f1b02ffb…`. Receipt JSON, Markdown, logs, and the invoked script are kept
in `run/`; two failed command-order attempts are retained in
`attempt1-failed/` and `attempt2-failed/`. Both failures came from placing
`--capacity` before `--output`; `qwen-model-bench` requires `--output` first.
These attempts are preserved as failure receipts, not measurement data.

Workloads were SwiGLU (rows 2048, K 5120, N 34816, output 17408) and
linear-add (rows 2048, K 17408, N 5120). Our three processes measured 224
launches each. Median kernel times were 547.2 us for
`nvfp4_a4_swiglu_prefill_tma_ldm` and 301.0 us for
`nvfp4_a4_linear_add_prefill_tma_ldm`.

The NInfer per-op bench samples were SwiGLU 541.4/6479.2/2848.8 us and
linear-add 3273.0/3236.0/3263.6 us. Each is a single cold launch per process
after an L2 flush: the results are outlier-dominated and are **not a valid
comparison**. The apparent 5–11x ratios are invalid. The only plausible
comparison is NInfer SwiGLU's 541.4 us sample against historical NInfer
T2048 standalone measurements of 544.4/304.8 us. Against those references our
results are at parity (about +1% SwiGLU and -1% linear-add). The NInfer
warm-steady per-op value was not measured in this run; the historical standalone
figures are not a substitute for that missing measurement.

## Decision

No per-op gap greater than 3% is established. The staged-source pair-column
candidates remain unregistered and have no flag, PTX, or operator-check
qualification; they are **not pursued**. Item 5 is closed as **no-gap** on the
available parity evidence, with the warm-steady NInfer measurement limitation
above. No 5–11x advantage or disadvantage is claimed from the invalid cold
samples.

## Omitted raw trace manifest

Raw `.nsys-rep` and `.sqlite` traces are excluded from this receipt to keep the
checked-in evidence bounded. SHA-256 values and byte sizes are listed below.
All other copied receipt files are at most 5 MB each; `.pgid`, `.bin`, and
token input dumps are excluded.

| Original receipt path | Bytes | SHA-256 |
| --- | ---: | --- |
| `a4-perop-a/NInfer-SwiGLU-rep1.nsys-rep` | 107853 | `03e8506894073bbbb9449424398a9c5dae64ab468e370bb7ff1755f2340a6375` |
| `a4-perop-a/NInfer-SwiGLU-rep1.sqlite` | 696320 | `82ad16c337ff00a2a722c5c15be19e2ea67c7617d958668c4352e55c84cb23cf` |
| `a4-perop-a/NInfer-SwiGLU-rep2.nsys-rep` | 107970 | `c1099712167ebf1efb9e9327023a2ad4771a1190f743b6d139db56d67856a8c1` |
| `a4-perop-a/NInfer-SwiGLU-rep2.sqlite` | 696320 | `9d6b528a159b639015836d48fac5471df36fcb62607e565ee440afa2a67a5435` |
| `a4-perop-a/NInfer-SwiGLU-rep3.nsys-rep` | 107848 | `f344a5a825194053baf5566d7c6ad808270bda83a7d809ee5c51fe8c0a0ac87f` |
| `a4-perop-a/NInfer-SwiGLU-rep3.sqlite` | 692224 | `802a687945a4de7cf2f5dbf4a44f27564786747644dc43adb7ad7256c02457b3` |
| `a4-perop-a/NInfer-linear-add-rep1.nsys-rep` | 108349 | `d0fb18c03d05adb4ab0adb4d14f73723b839cf06acf295f805c4f385b5d9061d` |
| `a4-perop-a/NInfer-linear-add-rep1.sqlite` | 696320 | `e75cc7f1431f6c89135869c10fc0d5c879cfc21c1eb874c01d3f5ff7ade64ed3` |
| `a4-perop-a/NInfer-linear-add-rep2.nsys-rep` | 108439 | `c0914e1c49a3b6ebc9201cf569fc754715b60d5f38ee28892cdd1599326384c6` |
| `a4-perop-a/NInfer-linear-add-rep2.sqlite` | 696320 | `36a69b2bb45bf8bd21ffe995bfef06aad69784e3517f56a4ae1d0a15d4ef3490` |
| `a4-perop-a/NInfer-linear-add-rep3.nsys-rep` | 108872 | `2c34c5b5bb87f796aad21bf15ce64958a433bdd515dcf20b1d5b995d2c95dd0e` |
| `a4-perop-a/NInfer-linear-add-rep3.sqlite` | 696320 | `df58f9994aaecb4fea1de57778826f96620363c5f08f40d569214344ef2f04f1` |
| `a4-perop-a/ours-both-rep1.nsys-rep` | 10641932 | `05833387f253bba12c143985a6675b107a2d43405100b4ac8024a4fe53779a3b` |
| `a4-perop-a/ours-both-rep1.sqlite` | 30629888 | `44edfd60e2b448916583c0f6eae16b2dbef10e1f8244b226280799d996d6f02a` |
| `a4-perop-a/ours-both-rep2.nsys-rep` | 10592599 | `2aa4eed28d0e9f4ac62aa5d3f941b4607c3a1af80177266c8ed99b1cfb825d91` |
| `a4-perop-a/ours-both-rep2.sqlite` | 30670848 | `2a6c1b8ef9ca441223c63dad95e34e8c8a7d211b57881849a000c9f5f0c92fba` |
| `a4-perop-a/ours-both-rep3.nsys-rep` | 10659110 | `00f99c7421bdf8c0fd0463871801529f0a6e33f8b28caec340d34bb78f81bd73` |
| `a4-perop-a/ours-both-rep3.sqlite` | 30625792 | `02cc9022c01b5cbbdc9fec10af3ef7388101b65cc4dfbbb6f3a59d34c699f682` |
| `a4-perop-a-attempt1/ours-both-rep1.nsys-rep` | 103534 | `73744f3154cbca98cd2a4382dbb5833921797741e94756c0acb1f8b4110ad3e8` |
| `a4-perop-a-attempt2/ours-both-rep1.nsys-rep` | 106656 | `5ef489fe9e7f624256514fb90f97179ef530ca3c77e688d4fc567a663c2e130b` |

Evidence directory size, including this README: 1,098,727 bytes (about 1.05 MiB).
