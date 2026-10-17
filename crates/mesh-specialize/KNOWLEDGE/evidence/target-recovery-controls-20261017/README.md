# Target recovery controls, 2026-10-17

Issue OPEN. Independently approved for bounded diagnostic scope only. These are failures, not a fix.
Source revision: `fd58feffc2d8473a6fe972299aff3fc5c5a1c79d`.
Read-only collection from Carrack; no workloads, GPU runs, services, or sources changed.

| Raw directory | Control | Workload / checker / task exit |
| --- | --- | --- |
| `raw/O` | depth1, graph auto | FAIL / 1 / 1 / 1 |
| `raw/E` | depth1, decode and verify graphs off | FAIL / 1 / 1 / 1 |
| `raw/F` | eager plus `MESH_SPECIALIZE_VERIFY_FUSED_GDN=on` | FAIL / 1 / 1 / 1 |

O's later planned depth1-off/depth4-auto/depth4-off cases remain NOTRUN in its receipt.
E is a separate control, not a rewrite of O's NOTRUN case. Depth4 remains untested.
Failure with actual graphs off shows graph execution is not necessary for this failure.
The root cause remains unknown; neither graph nor selector controls establish it.
In every control, accepted=0 has 127 fold-versus-fresh mismatched state regions.
Accepted=1 has 128 recovery-versus-serial mismatches; same-row M=2 fold2 passes.
Retained token IDs and cursors agree. Token agreement does not establish state equality.
At accepted=0 the second verify row uses wrong token 9663, outside the retained prefix.
Its unused output changes 3571 -> 557 with fusion on; the retained first output stays 9662.
This rejected-row difference is not a retained-token divergence or a demonstrated cause.
F's resolved norm-gating host selections rise 192 -> 480; conv selections stay 192.
These counters are host selections, not an independently traced GPU launch count.
No native MTP admission, sanitizer qualification, timing, or performance claim is made.

Invocation JSON preserves exact argv/env/cwd; raw checker, reports, comparison, selector,
source excerpts, provenance, service/health, cleanup, and preservation receipts are retained.
`remote-verification.json` records verified O42/E47/F49 manifests and O43/E48 preservation.
`remote-inventory.json` inventories every remote artifact with SHA-256 and bytes, including
excluded source dumps, archives, corpus, and bytecode with reasons. Originals stay remote.
The 22,490-entry source manifest is hash-bound, not copied; historical source checks remain
receipts, not a new full-tree rehash. No binary-to-source or launch-trace proof is added.
Run `python3 verify.py` here. `inventory.tsv` records payload hashes/bytes; `SHA256SUMS`
covers it and every other file except itself. Keep this directory append-free after sealing.
