# Plain-decode budget on current defaults

eager synchronized CUDA event attribution plus separate graph-on wall throughput.
Source: src/crates/mesh-specialize/src/kernels/cuda/resident_model_bench/stream_profile.rs:3-9, src/crates/mesh-specialize/src/kernels/cuda/resident_model_bench/stream_profile.rs:52-58, src/crates/mesh-specialize/src/kernels/cuda/resident_model_bench/stream_profile.rs:93-120

BF16 KV, speculation off, capacity 40960, 256 outputs, three fresh processes per arm/length. GPU0 RTX 5090.
All three expected hashes verified. See hash-verification.txt. Native source and bundle were not changed.

| Input tokens | Graph wall tok/s | Graph wall ms/token | Interval tok/s | Eager wall ms/token | Event sum ms/token | Sum/graph wall | Sum/eager wall | Launches/token |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 73.214 | 13.659 | 73.384 | 13.855 | 15.208 | 111.3% | 109.8% | 766 |
| 2048 | 72.934 | 13.711 | 73.096 | 13.905 | 15.286 | 111.5% | 109.9% | 766 |
| 8192 | 70.306 | 14.224 | 70.448 | 14.428 | 15.803 | 111.1% | 109.5% | 766 |
| 32767 | 61.278 | 16.319 | 61.413 | 16.524 | 17.911 | 109.8% | 108.4% | 766 |

## 512 tokens

| Family | ms/token | % eager event step | Launches/token |
|---|---:|---:|---:|
| NVFP4 SwiGLU | 3.6763 | 24.17% | 56 |
| FP8 GDN projection + conv | 2.6733 | 17.58% | 48 |
| NVFP4 MLP down | 1.9452 | 12.79% | 56 |
| FP8 linear + residual | 1.9079 | 12.55% | 72 |
| FP8 paired projections | 1.0798 | 7.10% | 24 |
| LM head | 0.7533 | 4.95% | 1 |
| FP8 attention query projection | 0.6597 | 4.34% | 16 |
| BF16 split attention core | 0.6540 | 4.30% | 32 |
| GDN other norms | 0.3507 | 2.31% | 96 |
| GDN recurrence | 0.3416 | 2.25% | 48 |
| RMSNorm | 0.3384 | 2.23% | 82 |
| Activation quantize | 0.2301 | 1.51% | 56 |
| Residual / SiLU / gather / greedy | 0.2022 | 1.33% | 67 |
| Attention prepare / append / gate | 0.1983 | 1.30% | 64 |
| GDN norm + gating | 0.1972 | 1.30% | 48 |

Item 12 target share: 48.85%. Item 13 attention-core share: 4.30%.

## 2048 tokens

| Family | ms/token | % eager event step | Launches/token |
|---|---:|---:|---:|
| NVFP4 SwiGLU | 3.6773 | 24.06% | 56 |
| FP8 GDN projection + conv | 2.6758 | 17.51% | 48 |
| NVFP4 MLP down | 1.9452 | 12.73% | 56 |
| FP8 linear + residual | 1.9086 | 12.49% | 72 |
| FP8 paired projections | 1.0824 | 7.08% | 24 |
| LM head | 0.7534 | 4.93% | 1 |
| BF16 split attention core | 0.7199 | 4.71% | 32 |
| FP8 attention query projection | 0.6586 | 4.31% | 16 |
| GDN other norms | 0.3539 | 2.32% | 96 |
| GDN recurrence | 0.3441 | 2.25% | 48 |
| RMSNorm | 0.3373 | 2.21% | 82 |
| Activation quantize | 0.2306 | 1.51% | 56 |
| Residual / SiLU / gather / greedy | 0.2045 | 1.34% | 67 |
| Attention prepare / append / gate | 0.1976 | 1.29% | 64 |
| GDN norm + gating | 0.1964 | 1.28% | 48 |

Item 12 target share: 48.64%. Item 13 attention-core share: 4.71%.

## 8192 tokens

| Family | ms/token | % eager event step | Launches/token |
|---|---:|---:|---:|
| NVFP4 SwiGLU | 3.6776 | 23.27% | 56 |
| FP8 GDN projection + conv | 2.6754 | 16.93% | 48 |
| NVFP4 MLP down | 1.9469 | 12.32% | 56 |
| FP8 linear + residual | 1.9090 | 12.08% | 72 |
| BF16 split attention core | 1.2179 | 7.71% | 32 |
| FP8 paired projections | 1.0819 | 6.85% | 24 |
| LM head | 0.7537 | 4.77% | 1 |
| FP8 attention query projection | 0.6597 | 4.17% | 16 |
| GDN other norms | 0.3549 | 2.25% | 96 |
| GDN recurrence | 0.3445 | 2.18% | 48 |
| RMSNorm | 0.3375 | 2.14% | 82 |
| Activation quantize | 0.2287 | 1.45% | 56 |
| Residual / SiLU / gather / greedy | 0.2122 | 1.34% | 67 |
| Attention prepare / append / gate | 0.2053 | 1.30% | 64 |
| GDN norm + gating | 0.1975 | 1.25% | 48 |

Item 12 target share: 47.05%. Item 13 attention-core share: 7.71%.

## 32767 tokens

| Family | ms/token | % eager event step | Launches/token |
|---|---:|---:|---:|
| NVFP4 SwiGLU | 3.6752 | 20.52% | 56 |
| BF16 split attention core | 3.3055 | 18.46% | 32 |
| FP8 GDN projection + conv | 2.6734 | 14.93% | 48 |
| NVFP4 MLP down | 1.9493 | 10.88% | 56 |
| FP8 linear + residual | 1.9066 | 10.65% | 72 |
| FP8 paired projections | 1.0850 | 6.06% | 24 |
| LM head | 0.7537 | 4.21% | 1 |
| FP8 attention query projection | 0.6592 | 3.68% | 16 |
| GDN other norms | 0.3608 | 2.01% | 96 |
| GDN recurrence | 0.3473 | 1.94% | 48 |
| RMSNorm | 0.3349 | 1.87% | 82 |
| Activation quantize | 0.2275 | 1.27% | 56 |
| Attention prepare / append / gate | 0.2233 | 1.25% | 64 |
| Residual / SiLU / gather / greedy | 0.2132 | 1.19% | 67 |
| GDN norm + gating | 0.1955 | 1.09% | 48 |

Item 12 target share: 41.50%. Item 13 attention-core share: 18.46%.

## Historical context

2026-10-08: 17.7 eager event ms/token, 790 launches/token; graph 61.4-61.6 tok/s.
2026-10-13: graph interval 13.597 ms/token; SwiGLU 3.640, GDN conv 2.677, FP8 linear+residual 1.998, NVFP4 down 1.942 event ms/token.
NInfer d44ab584 historical BF16 MTP0 tok/s at 512/2K/8K/32K: 76.8/76.4/74.9/69.8.
NInfer standalone T1: SwiGLU A16 65.2 us, NVFP4 linear_add 36.5 us, FP8 linear_add K6144 22.5 us, head 769.8 us. Cache conditions differ.
Historical sources: {
  "20261008": {
    "source": "crates/mesh-specialize/KNOWLEDGE/findings/stream-decode-profile-20261008.md:17-23",
    "profile_ms_token": 17.7,
    "launches_token": 790,
    "graph_tok_s_range": [
      61.4,
      61.6
    ]
  },
  "20261013": {
    "source": "crates/mesh-specialize/KNOWLEDGE/evidence/gap-budget-20261013/budget.md:8-26",
    "ours_graph_interval_ms_token": 13.597,
    "ninfer_d44ab584_ms_token": 13.022,
    "ours_family_ms_token": {
      "NVFP4 SwiGLU": 3.64,
      "FP8 GDN projection + conv": 2.677,
      "FP8 linear + residual": 1.998,
      "NVFP4 MLP down": 1.942
    }
  },
  "ninfer_d44ab584": {
    "source": "crates/mesh-specialize/KNOWLEDGE/findings/ninfer-reference-bench-20261009.md:14-20,41-53",
    "bf16_mtp0_tok_s": {
      "512": 76.8,
      "2048": 76.4,
      "8192": 74.9,
      "32767": 69.8
    },
    "standalone_us": {
      "NVFP4 SwiGLU A16": 65.2,
      "NVFP4 linear_add A16": 36.5,
      "FP8 linear_add K6144 A16": 22.5,
      "LM head": 769.8
    },
    "caution": "Historical standalone/cache conditions differ from eager event profiles; no new NInfer run."
  }
}

## Scope and interpretation

- Attribution profiles eight forwards at prompt+0..7, wall covers 255 decode intervals after first token in prefill.
- Per-launch synchronization perturbs timing; event totals exclude host allocation/copies and are not additive graph savings.
- Percent of decode step uses summed eager event time, not graph wall time. Coverage ratios are instrumentation comparisons, not missing-work fractions.
- Three fresh processes per arm per length; medians for whole-run metrics, arithmetic means of per-run family timings. No NInfer benchmark run.

Item 12 targets SwiGLU, GDN conv and FP8 pair, summed shares reported below. Item 13 targets the long-context BF16 split attention core. FP8 KV status-check sync and MTP draft Buffer::new are outside BF16 MTP-off execution and cannot explain this budget.

Cleanup and true return code: cleanup.json and task-exit.json. Console terminates with EXIT=.
