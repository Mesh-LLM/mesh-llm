# Interrupted d712 matched matrix

Diagnostic only: one alternating pair per listed cell, not seven-pair parity.
The user-requested pause interrupted the run after 16 completed producer
processes. All eight listed pairs have completed receipts; the interrupted
next producer is not included. No final confidence interval or PASS follows.

Root: `/data/parity4-evidence-20261025/fresh-parity-d712-20261102` on Carrack.
Runtime: frozen `attention-bundle-d712954489`; reference: pinned NInfer
`2c94555b8a74c3feff25df8a50b767c22961e559` through the matched adapter.
Capacity 40960, chunk ceiling 2048, 256 retained outputs, concurrency one,
raw-ID synchronous call-return contract. Values below come directly from
pair-zero `measured.json` attribution_metrics and request/memory fields.

| Profile | Input IDs | Prefill ours / NInfer, ms | Decode ours / NInfer, tok/s | Request cost ratio | Sampled memory cost ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16-off | 106 | 18.718 / 17.665 | 76.519 / 76.748 | 1.00425 | 0.98184 |
| bf16-off | 512 | 39.624 / 36.207 | 76.339 / 76.640 | 1.00589 | 0.98806 |
| bf16-off | 2048 | 134.456 / 127.060 | 75.272 / 76.291 | 1.01601 | 1.00735 |
| bf16-off | 8192 | 602.531 / 573.858 | 73.575 / 74.775 | 1.02200 | 1.00735 |
| bf16-off | 32767 | 3243.057 / 3091.877 | 68.685 / 69.666 | 1.03046 | 1.00735 |
| bf16-mtp1 | 106 | 18.521 / 18.014 | 123.024 / 127.116 | 1.03576 | 0.97866 |
| bf16-mtp1 | 512 | 39.385 / 36.762 | 133.112 / 135.117 | 1.01936 | 0.98687 |
| bf16-mtp1 | 2048 | 133.229 / 129.739 | 127.785 / 130.547 | 1.02710 | 1.01420 |

Ratios are ours divided by NInfer cost. Memory comes from external per-process
device high-water sampling, not allocator payload and not exact instantaneous
peak. The observations do not establish a general memory advantage. Decode
throughput is request-level; MTP acceptance and generated IDs can differ, so
these rows do not attribute a throughput difference to kernel execution cost.

Every observed prefill cost remains above the reference. The current optimized
106-token result is about 18.7 ms, not the older approximately 26.4 ms from a
different runtime revision. At 8K/32K the single-pair prefill gap is about 5%.
Fresh complete seven-pair evidence and a passing semantic/quality gate are
still required after any final runtime change. The interrupted directory must
not be overwritten or retroactively labeled complete.
