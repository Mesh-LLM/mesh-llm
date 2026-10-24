# Prefill families, ours vs NInfer dev 2c94555b (all four cells; attribute.py)

| KV | Prompt | Family | Ours ms | NInfer ms | Ours - NInfer |
|---|---|---|---|---|---|
| fp8 | pg19-8k | gdn | 73.8 | 58.7 | +15.1 |
| fp8 | pg19-8k | attention | 99.4 | 72.7 | +26.7 |
| fp8 | pg19-8k | nvfp4 gemm | 202.1 | 208.3 | -6.2 |
| fp8 | pg19-8k | fp8 gemm | 238.1 | 234.1 | +3.9 |
| fp8 | pg19-8k | norm/rope/elementwise | 13.9 | 12.0 | +1.9 |
| fp8 | pg19-8k | other | 0.0 | 0.0 | +0.0 |
| fp8 | pg19-8k | total | 627.2 | 585.8 | +41.4 |
| fp8 | wiki-32k | gdn | 296.7 | 235.3 | +61.4 |
| fp8 | wiki-32k | attention | 997.5 | 826.7 | +170.8 |
| fp8 | wiki-32k | nvfp4 gemm | 802.0 | 816.8 | -14.8 |
| fp8 | wiki-32k | fp8 gemm | 944.2 | 916.9 | +27.3 |
| fp8 | wiki-32k | norm/rope/elementwise | 55.7 | 47.3 | +8.3 |
| fp8 | wiki-32k | other | 0.0 | 0.0 | +0.0 |
| fp8 | wiki-32k | total | 3096.0 | 2843.0 | +253.0 |
| bf16 | pg19-8k | gdn | 73.9 | 58.5 | +15.4 |
| bf16 | pg19-8k | attention | 94.9 | 76.4 | +18.4 |
| bf16 | pg19-8k | nvfp4 gemm | 201.5 | 207.3 | -5.8 |
| bf16 | pg19-8k | fp8 gemm | 237.4 | 232.9 | +4.5 |
| bf16 | pg19-8k | norm/rope/elementwise | 14.0 | 11.9 | +2.1 |
| bf16 | pg19-8k | other | 0.0 | 0.4 | -0.4 |
| bf16 | pg19-8k | total | 621.7 | 587.5 | +34.2 |
| bf16 | wiki-32k | gdn | 296.6 | 233.8 | +62.7 |
| bf16 | wiki-32k | attention | 1260.0 | 1138.7 | +121.3 |
| bf16 | wiki-32k | nvfp4 gemm | 787.3 | 807.7 | -20.4 |
| bf16 | wiki-32k | fp8 gemm | 931.0 | 904.2 | +26.7 |
| bf16 | wiki-32k | norm/rope/elementwise | 55.5 | 47.6 | +7.8 |
| bf16 | wiki-32k | other | 0.0 | 1.4 | -1.4 |
| bf16 | wiki-32k | total | 3330.2 | 3133.5 | +196.7 |
