# Plain-decode gap: NInfer defaults (2026-10-16)

## Method
Graph-on throughput used three fresh ours processes per prompt; NInfer was
`d44ab584` on tiled prompt attention, decode attention v2, and loads-first
SWIGLU/PAIR defaults. Attribution compares eager CUDA-event profiles with
NInfer `nsys --cuda-graph-trace=node`; diagnostic, not additive, due to
different instrumentation overhead.

## Throughput
| Prompt tokens | Ours tok/s | NInfer tok/s | Ours vs NInfer |
| ---: | ---: | ---: | ---: |
| 512 | 75.361 | 76.872 | -1.97% |
| 2,048 | 74.331 | 76.338 | -2.63% |
| 8,192 | 72.686 | 74.797 | -2.82% |
| 32,767 | 67.880 | 69.705 | -2.62% |

## Attribution (ms/token, ours minus NInfer)
| Family | 512 | 32,767 |
| --- | ---: | ---: |
| Other | +0.87 | +0.91 |
| Attention | +0.44 | +0.60 |
| GDN proj+conv | +0.18 | +0.18 |
| FP8 linear+residual | +0.12 | +0.11 |
| SwiGLU | +0.10 | +0.09 |
| MLP down | +0.10 | +0.09 |

The large `Other` difference is likely instrumentation-inflated. See
`p5-decode-gap-a/gap.json` and the raw receipts.
