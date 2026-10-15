# FP8 KV default qualification

Decision: FP8 KV is not the default. It remains opt-in with `MESH_SPECIALIZE_KV_DTYPE=fp8`; the default is bf16.

The timing gate is complete and failed. It used 126 valid samples: 7 AB/BA pairs across 9 cells, comparing our bf16 KV (recorded as side `ninfer`) with our fp8 KV (side `ours`); both sides are this runtime, not NInfer.

Evidence files include the source report and gate, samples, memory/divergence records, runner, console log, and lifecycle receipts. `raw-manifest.txt` hashes and sizes every excluded file under the Carrack output directory; raw run trees, rejected selector attempts, inputs, and journals are not copied. The raw `result.json` and `memory.json` alone exceed 3 MiB, so the full evidence directory exceeds the 3 MB target; these required source files are preserved unmodified.

FP8/bf16 ratios:
- Prefill: 0.7–1.5% slower in every cell.
- Decode at 512 / 8192 / 32767 tokens:
  - mtp0: 0.992 / 0.992 / 0.984
  - mtp1: 0.976 / 0.994 / 0.869
  - mtp4: 0.952 / 0.774 / 0.398
- Full request at 512 / 8192 / 32767 tokens:
  - mtp0: 1.008 / 1.008 / 1.014
  - mtp1: 0.997 / 0.988 / 1.056
  - mtp4: 1.006 / 1.183 / 1.415

NVIDIA-SMI observed about 1070 MiB less memory with FP8. This is not a transient peak measurement.

Token divergence from bf16: token 8 at 512, token 4 at 8192, token 13 for mtp1 at 8192, and token 227 at 32767. No divergence for mtp1 at 32767.

Quality was not measured. `qwen-model-score` uses legacy execution unless `MESH_SPECIALIZE_EXECUTION=stream` (`resident_model_score.rs:630-634`); legacy execution rejects FP8 (`resident_model.rs:454`, `kv_dtype.rs:136-143`).

The first 42 mtp0 attempts used the invalid selector `mtp0`. Their files remain on Carrack only at `V/fp8kv-a/rejected-mtp0/`.
