| KV | Prompt | Family | Ours ms | NInfer ms | Ours - NInfer |
|---|---|---|---|---|---|
| fp8 | pg19-8k | gdn | 74.0 | 58.8 | +15.2 |
| fp8 | pg19-8k | attention | 117.7 | 72.1 | +45.7 |
| fp8 | pg19-8k | nvfp4 gemm | 202.5 | 208.2 | -5.7 |
| fp8 | pg19-8k | fp8 gemm | 253.0 | 234.9 | +18.1 |
| fp8 | pg19-8k | norm/rope/elementwise | 13.9 | 11.9 | +2.0 |
| fp8 | pg19-8k | other | 0.0 | 0.0 | -0.0 |
| fp8 | pg19-8k | total | 661.0 | 585.8 | +75.2 |
| fp8 | wiki-32k | gdn | 296.6 | 235.5 | +61.0 |
| fp8 | wiki-32k | attention | 1198.5 | 819.8 | +378.8 |
| fp8 | wiki-32k | nvfp4 gemm | 798.7 | 818.2 | -19.5 |
| fp8 | wiki-32k | fp8 gemm | 997.5 | 918.6 | +78.9 |
| fp8 | wiki-32k | norm/rope/elementwise | 55.5 | 46.9 | +8.6 |
| fp8 | wiki-32k | other | 0.0 | 0.0 | -0.0 |
| fp8 | wiki-32k | total | 3346.7 | 2839.0 | +507.8 |
| bf16 | pg19-8k | gdn | 73.8 | 58.7 | +15.1 |
| bf16 | pg19-8k | attention | 94.8 | 76.6 | +18.2 |
| bf16 | pg19-8k | nvfp4 gemm | 201.8 | 207.2 | -5.4 |
| bf16 | pg19-8k | fp8 gemm | 251.7 | 233.6 | +18.0 |
| bf16 | pg19-8k | norm/rope/elementwise | 14.0 | 11.8 | +2.2 |
| bf16 | pg19-8k | other | 0.0 | 0.4 | -0.4 |
| bf16 | pg19-8k | total | 636.1 | 588.4 | +47.7 |
| bf16 | wiki-32k | gdn | 296.2 | 234.1 | +62.1 |
| bf16 | wiki-32k | attention | 1259.9 | 1128.4 | +131.5 |
| bf16 | wiki-32k | nvfp4 gemm | 788.1 | 809.0 | -20.9 |
| bf16 | wiki-32k | fp8 gemm | 986.2 | 907.2 | +79.1 |
| bf16 | wiki-32k | norm/rope/elementwise | 55.4 | 47.3 | +8.1 |
| bf16 | wiki-32k | other | 0.0 | 1.3 | -1.3 |
| bf16 | wiki-32k | total | 3385.9 | 3127.3 | +258.6 |
