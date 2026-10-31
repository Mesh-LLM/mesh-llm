# Stacked confirmation of the 2026-10-30/31 default promotions

Default stack at `60197e8029` (before the day's promotions, bundle `helper-dead-head`) vs the default
stack at `577b99011e` (bundle `helper-pattn-auto-gates`). Every `MESH_SPECIALIZE_*` selector was unset.
Carrack GPU0 RTX 5090, MTP4, pg19 8192-token prompt, 256 outputs, capacity 40960, graphs auto,
7 alternating pairs per KV. Script `inputs/stack-run.sh`; evidence `/data/parity4-evidence-20261025/stack-20261031`.

Promotions in the delta: five-row FP8 verify projection (40c494c4bb), device proposal handoff
(a8f0018ee2), MTP draft attention MMA (8d3d1682b3), PDL on the verify graph (a774762e87),
FP8 prompt vector IO (577b99011e), and the dead-code removals (0993b893d0, f86c09168f).

| KV | Decode ms/round old -> new | Paired ratio | tok/s | Prefill ms old -> new | Prefill ratio | IDs |
|---|---|---|---|---|---|---|
| BF16 | 17.036 -> 16.734 | 0.9824 | 176.8 -> 180.0 | 601.39 -> 603.53 | 1.0036 | identical 7/7 |
| FP8 | 16.807 -> 16.687 | 0.9929 | 171.1 -> 172.4 | 606.70 -> 604.26 | 0.9964 | identical 7/7 |

No run failed. The gains combine roughly additively: the per-candidate FP8 decode gains sum to
-0.142 ms/round, and the stack measured -0.120. BF16 gains more because MTP draft attention applies to BF16 V only.

Open item: BF16 prefill is 0.36% slower (+2.1 ms; per pair +0.15..+0.47%). None of the promoted
defaults targets BF16 prefill; a per-selector bisect (`inputs/bf16-prefill-bisect.sh`) is queued.
