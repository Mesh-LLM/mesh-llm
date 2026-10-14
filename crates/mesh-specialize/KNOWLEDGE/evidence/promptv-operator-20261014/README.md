# FP16 V prompt attention operator receipts

Carrack RTX 5090, SM120; three fresh processes, each using five warmups and 50
single-launch CUDA-event samples per kernel. Command:

```sh
bundle/xtask specialize candidate-prompt-v-fp16-check \
  --ptx bundle/probes.ptx --device 0 --output promptv-op/run-N.json
```

At rows 2048, values are medians of the three process medians:

| Keys | BF16 V, pipelined (us) | FP16 V, staged (us) | FP16 vs BF16 |
| ---: | ---: | ---: | ---: |
| 8192 | 2682.048 | 2680.064 | -0.074% |
| 32767 | 11527.136 | 11523.056 | -0.035% |

All outputs were bit-exact. Production BF16 prefetches next K and preloads V;
the staged FP16 candidate does not. Register counts were 236 vs 249.

**Decision: item 2 CLOSED.** The staged FP16-V kernel gives no material gain;
session-wide FP16 V (about 18 readers) is not pursued. The 38.5% 32K gap vs
NInfer (`f9114f8cd`) is not attributed to V storage; it remains open and is
likely schedule-related.

Build artifact identities:

- xtask SHA-256: `6434d823959927c975579e15db8fd63a58db982ecfd8b30ecde92504f12840f3`
- PTX SHA-256: `f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330`

Receipts are retained as text JSON/log/script/hash files here; binary bundle
artifacts and excluded GPU/tool outputs are intentionally omitted.
