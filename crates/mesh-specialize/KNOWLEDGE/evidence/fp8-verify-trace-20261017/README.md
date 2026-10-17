# Paired FP8 verify trace, diagnostic only

Independent review: **APPROVED for narrow diagnostic attribution, not qualification**. See `review.md`.
One BF16 process first, one FP8 process second; two Nsight traces, no extra runs.
Frozen wiki-32k fixture: 32767 IDs; MTP4, 256 outputs, capacity 40960.
Exact argv/env/rc, fixture recipe and bindings are unchanged in `originals/`.
Bundle xtask SHA256: `0bd7c3494e0e53db83e4cef889b6f32f6634428a29763dc22016336caa43a980`.
Bundle PTX SHA256: `0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`.
Model SHA256: `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.
Model path and bundle paths are in `originals/input-bindings.sha256`.

| Measurement | BF16 | FP8 |
| --- | ---: | ---: |
| Host verify, ms | 1167.488 | 3373.214 |
| Attention partial GPU sum, ms | 181.413129 | 2339.621417 |
| Measured rounds | 65 | 67 |
| Partial GPU ms/round | 2.790971215 | 34.919722642 |

Different KV outputs and 65/67 rounds prevent an identical-workload causal claim.
Profile overhead applies; no unprofiled gain, new defaults, or cross-engine equivalence.
Host verify, GPU durations, graph envelopes, waits and API times overlap. Never add them.
Status-pattern synchronous D2D totals 4.174 ms inclusive host time in selected FP8 intervals.
This is not exact status callsite proof: exported memory `callchainId` values are null.
Nsight reports driver 13.4 unsupported and uses CUDA 12.8 tracing libraries.
CPU kernel stacks unavailable at perf paranoid 2; retained user LBR wait stacks are bounded.
See original attribution, SQL, schemas and replay windows for scope and deduplication rules.
The 14 same-KV archive comparisons are retained claims with source hashes, not cross-KV equivalence.

Raw proof remains on `carrack.patio51.com` under
`/home/ndizazzo/dev/mesh/worktrees/fp8-verify-trace-20261017.JGftTh`.
`source-inventory.json` lists every regular original, absolute/relative path, SHA256, bytes,
and copied path or exclusion reason, including empty analysis log and generated cache.
All original hashes matched before/after copying; all 55 original SHA256SUMS entries passed.
Original manifest omits itself, `hashes-verified.log`, and pycache. No self-reference failure;
its log/cache coverage gap is explicit here and covered by the new complete source inventory.
No SQLite, nsys binary, full bench report or token fixture is copied. Originals stay untouched.
Never execute archived `analyze.py`, `run.sh`, or `finalize.sh` against immutable originals.
Run `python3 verify.py` locally. `package-inventory.json` hashes every other package file;
it excludes itself to avoid recursion. `collect.py` reproduces collection only in a fresh directory.
`checks.txt` records local command exits. No GPU, services, permissions, or product code changed.
