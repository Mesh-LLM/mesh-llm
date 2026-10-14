# Prompt V storage operator comparison

Status: item 2 CLOSED. The staged FP16-V prompt kernel shows no material gain;
session-wide FP16 V (about 18 readers) is not pursued. No isolated V-format
attribution or promotion.
Source: working tree based on staged 18d16bf4 plus committed item-23 code and
the unstaged `candidate-prompt-v-fp16-check` harness. No device source changed.

Carrack GPU0: RTX 5090, SM120, UUID
`GPU-80ded6bd-1a89-2628-3d94-902187dbab1d`, driver 615.71.09 (API 13040).
Rust: nightly-2026-09-25, rustc 1.100.0-nightly f7575a9da.
Receipts: `/home/ndizazzo/dev/mesh/worktrees/promptv-op-20261014.ZE3ikm/`.

## Recipe

Fresh tar snapshot, no git, serial build under `/tmp/mesh-specialize-build.lock`
and systemd scopes with MemoryMax=40G. `just specialize-tools-build` and
`just specialize-ptx` both exit 0. Three fresh processes under the GPU0 flock:

```sh
bundle/xtask specialize candidate-prompt-v-fp16-check \
  --ptx bundle/probes.ptx --device 0 --output promptv-op/run-N.json
```

Default cases: rows 2048, keys 8192 and 32767, past=keys-rows, capacity=keys.
Q/K/V use deterministic signed random values in [-1,1], represented as BF16.
The FP16 V input is host RNE conversion of exactly the same BF16 V values.
Q heads=24, KV heads=4, width=256. Raw output is null, as in production.
Each kernel gets five warmups and 50 single-launch CUDA-event measurements.
Host conversion, allocation, transfers and JIT are outside timing.

## Results

Times are the median of three process medians, in microseconds.

| Keys | BF16 pipelined | FP16 V | FP16/BF16 |
| --- | ---: | ---: | ---: |
| 8192 | 2682.047963 | 2680.063963 | 0.999260267 |
| 32767 | 11527.135849 | 11523.056030 | 0.999646068 |

All six comparisons: max absolute/relative error 0, no nonfinite values,
no tolerance failures across 12,582,912 BF16 output elements per comparison.
Tolerance: absolute 0.00025 plus relative 0.01; relative reporting uses a 1e-8 floor.
Per-process samples and p10/p90 are in `promptv-op/run-{1,2,3}.json`;
aggregate is `promptv-op/result.json`.

## Schedule limitation

Both kernels use 64x64 tiles, 128 threads, and three 32 KiB swizzled Q/K/V
tiles. Production `attention_prompt_pipelined.rs:427-448` waits/converts V,
prefetches next K, and preloads the first V fragment before softmax.
The FP16 candidate `attention_v_fp16/prompt.rs:21-44` computes softmax
before waiting for V and prefetching next K. It is explicitly non-pipelined
at lines 47-50. Production also specializes full tiles and uses immediate
ldmatrix offsets. JIT registers: 236 vs 249; local bytes: zero for both.

The measured 32K difference is only 0.0354%, but mixes format and scheduling.
This staged FP16-V kernel gives no material gain, so session-wide FP16 V
(about 18 readers) is not pursued. The 38.5% 32K gap against NInfer at
`f9114f8cd` is not attributed to V storage; it remains open and is likely
schedule-related.
These final-chunk-shaped operator times are not the 6058/4374 us model-profile
averages across all 32767-token prompt chunks. Append-time conversion cost,
real model activations, quality and whole-model throughput were not measured.

## Identity and cleanup

- xtask SHA256: `6434d823959927c975579e15db8fd63a58db982ecfd8b30ecde92504f12840f3`
- PTX SHA256: `f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330`
- NInfer active before/after; Comfy inactive before/after; health HTTP 200.
- `cleanup.json`: restored=true; `task-exit.json`: measurement/overall exit 0.
- macOS check/Clippy and no-console-print passed. Extra Linux Clippy failed on
  twelve pre-existing CUDA diagnostics outside the harness; retained in
  `evidence/clippy.log` and `build-attempt1.console.log`. Release build passed.

Durable rule: match the pipelined schedule before assigning a causal fraction
of a model-profile gap to V representation.

Operator receipts: [promptv-operator-20261014](../evidence/promptv-operator-20261014/README.md).
