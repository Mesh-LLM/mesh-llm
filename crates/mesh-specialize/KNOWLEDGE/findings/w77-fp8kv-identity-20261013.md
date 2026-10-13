# w77 revision identity qualification, 2026-10-13

Ten baseline/candidate pairs passed full 256-token generated-ID equality. All
20 reports completed, and every MTP report recorded
`verify_argmax_chain_equal=true`. This is one bounded revision-identity increment,
not completion of the 27-item goal or qualification against NInfer.

The original run started at 05:05:58 EDT on 2026-10-13 and finished at 05:29:57.
`runner-result.json` records runner rc 0, checker rc 0, restoration true, and
success true. `result.json` records `w77-result-v1`, `status=passed`,
`valid=true`, and no reasons. Every pair has `first_mismatch=null`.

## Exact identities and environment

| Item | Identity |
| --- | --- |
| Baseline revision | `292fdcc76e24462e43d472dc46664e4dee9fd912` |
| Candidate revision | `af444843b90c9d30aa3a357bc5ec719701f96e3b` |
| Model | `qwen3_8_27b_nvfp4.ninfer`, originally `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` |
| Model SHA-256 | `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82` |
| Baseline xtask SHA-256 | `696d9c61466931951a74a17052df98f4a30fa0308e58dbb5c4a2e05aafdaeb5d` |
| Candidate xtask SHA-256 | `aa05b3a7d4b4c13de2b58e9a03133c04fa93062521057048316d6a81b1f30e32` |
| Both PTX SHA-256 | `3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd` |
| GPU | Carrack GPU0, RTX 5090, UUID `80ded6bd-1a89-2628-3d94-902187dbab1d` |
| Driver | `615.71.09` |
| rustc | `1.100.0-nightly (f7575a9da 2026-09-24)` |
| cargo | `1.100.0-nightly (98a09e7e7 2026-09-21)` |

Clocks weren't sampled during requests. No speed or memory claim follows from
this run. The host binaries differ, but the pinned PTX bytes are identical.
Revision labels and file hashes bind the runner's evidence; the checker doesn't
independently attest how a binary was built or which code executed.

## Passed cases

Each row uses one repetition per role and 256 fixed output tokens. Equality is
between revisions within a case, not between BF16 and FP8 or between MTP modes.

| Prompt tokens | KV | Mode | Derived capacity, both roles | Result |
| --- | --- | --- | --- | --- |
| 512 | BF16 | off | 767 | All 256 IDs equal |
| 512 | BF16 | mtp1 | 768 | All 256 IDs equal; MTP chain equal |
| 512 | BF16 | mtp4 | 768 | All 256 IDs equal; MTP chain equal |
| 512 | FP8 | off | 767 | All 256 IDs equal |
| 512 | FP8 | mtp1 | 768 | All 256 IDs equal; MTP chain equal |
| 512 | FP8 | mtp4 | 768 | All 256 IDs equal; MTP chain equal |
| 2048 | BF16 | mtp4 | 2304 | All 256 IDs equal; MTP chain equal |
| 8192 | BF16 | mtp4 | 8448 | All 256 IDs equal; MTP chain equal |
| 8192 | FP8 | mtp4 | 8448 | All 256 IDs equal; MTP chain equal |
| 32767 | BF16 | mtp4 | 33023 | All 256 IDs equal; MTP chain equal |

These are derived benchmark capacities, not a matched 40960-capacity trial.
The FP8 coverage at 8192 doesn't qualify longer FP8 contexts.

## Runner and checker contract

The checked-in [w77 usage](../evidence/matched-runner-20261011/README.md#w77-revision-identity-usage-2026-10-13)
describes the manifest and reproduction commands. The original invocation was:

```bash
root=/home/ndizazzo/dev/mesh/worktrees/w77-identity-20261013.59Ofd9
bash "$root/w77.sh" "$root/manifest.json" "$root/w77"
```

`w77.sh` hashes the model, each role's xtask/PTX, and each input file against the
manifest. It clears inherited `MESH_SPECIALIZE_*` variables, selects GPU0,
alternates baseline-first and candidate-first by case, and launches each role
in its own process group with a 1500-second timeout. The command is
`xtask specialize qwen-model-bench`, including long prompts, with the manifest's
tokens, output count, PTX, KV dtype, and speculation mode.

The pair checker requires rc 0 receipts with matching revision/hash/config
fields, complete reports without errors, matching model/PTX hashes, exact prompt
IDs, one repetition, the requested mode/KV dtype/output count, positive equal
capacities, and full generated-ID equality. MTP requires the report's chain-equal
flag. The final checker requires prior successful pair verdicts, freshly
rechecks every pair and artifact, and validates cleanup. A stale green verdict
isn't sufficient. Token-file hashes cover file bytes; generated-ID hashes use
little-endian u32 encoding.

Cleanup restored the initially active USER `ninfer-qwen38.service`, observed
HTTP 200 at `http://127.0.0.1:1235/health`, and stopped owned process groups.
The parent recorded the run's tmux session absent after cleanup.

## Separate sanitizer and tooling evidence

Pinned baseline and candidate unfiltered graph-MTP4 synccheck each exited 0 with
`ERROR SUMMARY: 0 errors`. Both used 512 input tokens, 16 outputs, BF16 KV, and
one repetition. Each completed with chain equality and verify-graph capture
and replay, 3 captures and 3 replays. The preserved `san-repro.sh` uses
`compute-sanitizer --tool synccheck --error-exitcode 97` without a kernel filter,
a 5400-second timeout, and a USER scope with `MemoryMax=48G` and
`MemorySwapMax=0`. Its cleanup also returned rc 0 and HTTP 200.

The original w76 unfiltered synccheck exit 11 remains retained. These pinned
reruns didn't reproduce it; no sanitizer root cause is certified. Don't merge
this result with the separate historical filtered memcheck explanation.

The original QA logs show 17 Python checker tests passing. Shell fixtures passed
real-checker success, inactive-service and mismatch cases, negative identity,
malformed-report, child/final-check/restore/health failures, and TERM cleanup
with nested owned processes gone. They also reject output reuse, missing output
parents, nonabsolute or `@` runner artifact paths, and legacy `mtp0`. Bash and
basedpyright LSP servers were unavailable and installation was declined.

The first gate review found that arbitrary extra role metadata could override
the case's KV, speculation mode, or output count. The original manifest contains
no conflicting fields. The corrected checker copies only revision and xtask/PTX
hashes from a role, leaving case requirements authoritative. Six pair/final CLI
regressions reproduced the false passes before the correction and reject them
after it. All 23 checker tests and the runner fixtures pass with this correction.

At 10:50:15 EDT, the corrected checker revalidated all ten original pairs on a
fresh copy on Carrack and returned 0. The original result SHA-256 stayed
`dd87b57aa6e8c1d6efda56e24008c1adf761800f64af85f1d194002439a8f581`.
The replay required no GPU inference or service change. The corrected checker
SHA-256 is `6b7b66d35c183887342b219b2794d10e05445fe7ea2f10753aee5b350d832614`.

## Evidence and remaining qualification

The parent-owned durable artifact is
[KNOWLEDGE/evidence/w77-identity-20261013/run.tar.gz](../evidence/w77-identity-20261013/run.tar.gz).
It preserves inputs, original reports, receipts, QA logs, sanitizer records,
orchestration scripts, and provenance. The archive's checksum is beside it in
`run.tar.gz.sha256`; the evidence directory's `QA.md` maps scenarios to records.
The original archive is unchanged. `checker-B1.tar.gz` and its own checksum
preserve the later correction, red/green tests, runner regression, and replay.
Original local inspection used
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/w77-20261013.fjmhZz`.
Use bounded `jq` projections of `w77/result.json`, which embeds full reports,
rather than reading it wholesale.

Quality, the full NInfer matrix, matched 40960 capacity, longer FP8 contexts,
final memory, seven-pair confidence intervals, and speedup remain unqualified.
No whole-goal completion or broad sanitizer-clean claim follows from ten
revision pairs and two short synccheck runs.

Durable rule: bind every identity comparison to exact artifact and input hashes,
check the complete generated sequence and cleanup, and keep failed sanitizer
evidence even when a pinned rerun is clean.
