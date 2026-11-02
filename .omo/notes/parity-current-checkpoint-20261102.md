# Current parity execution checkpoint

RESUMED by explicit user instruction after checkpoint 475bbbc14d. See
`.omo/RESUMED-HANDOFF-20261102.md` for the new channels. No new dispatch is allowed.

Historical pause: All subagents finished; no new dispatch is allowed.
Owned GPU jobs and local watchers were stopped. The monitor table below is
historical, not live. Read `.omo/PAUSED-HANDOFF-20261102.md` before resuming.
The matrix retains 16 completed process receipts, not a completed matrix.

This checkpoint records active work, not C1-C4 acceptance.

## Verified increments

- `8bb15bd613`: current-run racecheck admission. Bash syntax, source-aware
  ShellCheck, runner fixtures, selector fixtures, and rejection fixtures passed
  on the integrated files. Synthetic matching evidence deliberately fails the
  real checker. Authentic positive stack coverage remains unrun.
- `ef7d9de998`: GDN NLL at rows 6/8/9/10 passes with independent repeats.
  Ten-row overall change is -0.0273760%, over 49,148 targets. The independent
  oracle passes 58/58 cases, including all ten full-width GDN cases.
- `58317c06e1`: technique ledger refresh against runtime d712954489. No
  mechanism is newly marked matched or superior.

Five benchmark invocation sites now put `--output` before optional `--capacity`,
as required by the frozen parser. Bash syntax, ShellCheck, 82 attention safety
fixtures, and 59 timing fixtures passed. A CPU-only frozen-binary invocation
reached the deliberately missing PTX file rather than rejecting CLI syntax.
Corrected scripts were deployed to the owned Carrack inputs directory.
The failed original directories remain intact.

## Frozen artifacts

Carrack workspace: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`.
Runtime: `attention-bundle-d712954489`, source `attention-source-d712954489`.
Both remain separate from the evidence-only runner overlay
`inputs/qualification-admission-8bb15bd613`. The overlay's runner SHA-256 is
`2df0beabd23de347e1ac7147bacf14f693e0b77e4ee232148f55add4b7f7d966`;
checker SHA-256 is
`0f00f70eb7638c9d7ccf6f23a78c06e9bcd14e34fe632c06daa9c94a34b79995`.
Local and remote hashes match. Do not overlay evidence tools onto the frozen
runtime source, whose hash and archive bytes bind the matrix.

## Pending observable work

All GPU work uses `/tmp/mesh-specialize-gpu0.lock`; processes may interleave
between modes when a chain releases and reacquires that lock.

| Monitor | Work | Scope |
| --- | --- | --- |
| `mon_6GARNDFX2ZVQQWH6` / `bash_264` | Quality completed; safety waiter intentionally stopped | All three NLL comparisons pass; known dump/verdict issue must be fixed before safety/timing resume |
| `mon_X6PBZT82QBXJRSMX` / `bash_310` | Exited 3 at first GDN memcheck | Application completed; dump/error-summary interaction under review, no safety pass |
| `mon_04E1XHN3JC83ZZ8W` / `bash_335` | Fresh matched matrix collection | 35 cells, seven alternating pairs, 490 serial producers |
| `mon_HHCVJM8P886NCAFX` / `bash_347` | Four current boundary trace/global-dump/SASS partitions | d712, BF16/FP8, graph off/auto; fresh coverage review required |
| `mon_3G8AJ2RVPV8D77TF` / `bash_349` | Isolated QK address code-generation screen | Offline PTX/ptxas/SASS only, serial build lock; no device qualification |
| `mon_F00SQ88S8EVJB7NJ` / `bash_354` | Current-default ordinary/speculative identity diagnostic | BF16 eager fresh 2047/depth4; same-state verify comparison, no waiver |
| `mon_M9Z8V76791QFCWZN` / `bash_393` | Corrected independent QK device gates | Uses v4 host with distinct poison and every-launch output guards; no device pass yet |
| `mon_FKM1SH5915EY824G` / `bash_412` | Fresh pinned NInfer reference invocation capture | Original scorer unchanged; six new command/log/status reports; provenance review still required |
| `mon_XC3BQ9MPD7HGKA5T` / `bash_432` | Actual NInfer corpus token observation | GDB reads four token vectors, stops only its owned scorer before scoring; not a scoring-success receipt |
| `mon_HGX77KYQBB0TRYQJ` / `bash_438` | Six additional independent operator checks | Frozen d712, original exits/reports; not the combined 28-check operator row |
| `mon_NNS0GP4R5F32BGX3` / `bash_449` | Four-item task smoke capture | Nine processes, vocabulary-resolved answer IDs, no capability-accuracy claim |

Matrix root: `/data/parity4-evidence-20261025/fresh-parity-d712-20261102`.
The binder verified bundle receipts, every archived source byte, actual artifact
and embedded-tokenizer hashes, adapter receipt, GPU identity, and pinned NInfer
source. Full CPU prechecks passed: 490 command slots admitted; empty-sample gate
INCOMPLETE with zero failures; stub run reached producer slot zero.

The matrix is explicitly collection-only. `quality.json` contains the archived
empty array, and `quality-pending.json` records that C2 is incomplete. Retained
real `parity-run/samples.json` can later be adjudicated with genuine complete
current-source quality through `parity-gate`, without rewriting historical
receipts. FP8/MTP4 in the fastest profile is provisional and unmeasured.
Quality mode does not certify the original speculative token-ID identity
objective. The 10 ms memory sampler records sampled device high-water, not an
exact instantaneous peak.

`/data` had only 13 GB free, versus 178 GB on `/home`. The first waiting trace
wrapper was stopped before launching inference; its identified orphaned wrapper,
collector, and flock processes were terminated and verified absent. Its small
`/data/.../racecheck-trace-d712-bf16-off-20261102` directory remains as an
aborted preflight. The replacement writes large state/trace/SASS artifacts under
`RT/evidence/racecheck-trace-d712-KV-GRAPH-20261102-home`. Approved deletions
remain deferred until after final runs, as specified in the removal ledger.
The first relocated wrapper exited before locking because `RT/evidence` did not
exist. The parent directory was created, and only then was the replacement above
queued. No inference or trace output was overwritten.

## Next evidence work

Review current trace/SASS/global dumps before deriving family windows and
sidecars. Precollect family reports, preserve original commands and raw dumps,
run native offline replay, and only then use authentic identical reuse for
runner admission. Never predict report hashes or update sidecars concurrently
with the final runner. A bounded stack row cannot complete the 406-row suite.

Postvalidate GDN timing and producer reports with the committed reviewed
validators, rather than trusting the original launcher predicates alone.
The long-prefill QK-base candidate is an unapplied product patch at
`.omo/notes/attention-qk-bases.apply_patch`. Its integer proof passed 6,144 Q and
24,576 K addresses plus a rejecting malformed variant. Four candidate source
copies were created under `.omo/notes/qk-address-candidate/` and staged as an
isolated remote overlay. The code-generation screen builds a fresh archived
d712 tree at `RT/qk-source-d712-address`, never the frozen source or bundle.
The code-generation screen exited 0. V3/VIO registers drop 255 to 254; all three
entries remain spill/stack-free. V3/VIO whole-entry IADD count drops 104 to 93;
VIO MOV drops 253 to 251. LDSM=104 and QMMA=64 remain unchanged. V2 registers
drop 254 to 244, IADD 84 to 78, while MOV increases 225 to 229. These are offline
whole-entry observations, not an isolated QK timing result or a model speedup.
Comparison: `RT/qk-source-d712-address/out/comparison.txt`. A separate frozen
old-module device oracle is being prepared; no device safety result exists.

The historical non-NLL `quality-rows-build.py` waives ordinary/speculative
continuation mismatch. Do not use it for the active literal identity objective.
The current-default diagnostic retains the native comparator failure and the
same-state serial/batched verify observations. Historical 2047 divergence does
not prove d712 still fails or identify one responsible kernel.

C1-C4, approved removals, service restoration, and final evidence packing remain
open. Preserve unrelated stream-control-comparison changes and `.senpi/`.

## Host oracle and nine-row attention update

The optional dual-module oracle is integrated locally, with the kernel candidate
still unapplied. Linux formatting and Cargo check passed after replacing the
unsupported sha2 digest LowerHex formatting with `hex::encode`. Clippy rejected
the new CLI test module because production items followed it. Sol worker
`st_01a199bb` owns that correction and the device-gate launcher. No suppression
or weakened test is approved. The failed logs remain in
`RT/tmp/qk-oracle-host-gates-fa928176a6{,-v2}`. The separate host tree is
`RT/qk-oracle-host-fa928176a6`, target `RT/tmp/qk-oracle-target-fa928176a6`;
the existing authenticated replay executable is not replaced.

Attention `r9-comparison.json` passed decode NLL over 49,148 targets: control
1.6142436885320754, candidate 1.6144447655993608, relative increase 0.0124564%,
full-logit repeatability true. Its largest domain increase is 0.0698396% for
English reference. One target loses more than 2 nats, within the unchanged tail
gate. Rows 10/11 and attention safety/timing remain pending; default stays off.

The user's latest instruction assigns coding and reading tasks to GPT workers,
favoring 6.1: Luna for narrow mechanical work, Terra for bounded moderate work,
Sol for harder implementation/reasoning, Astra for deeply complex work. Parent
coordinates, reviews, integrates, and serially executes Carrack work. Current
additional workers are `st_01a199d7` for a read-only retained-storage measurement
script and `st_01a199d8` for an honest current-quality join contract. Do not reuse
the historical identity waiver in the quality exporter.

The Sol Clippy correction was applied unchanged. Linux v3 host validation now
passes formatting, Cargo check, Clippy with warnings denied, 1,902 library tests
with zero failures and one existing ignored test, one CLI test, and the supported
`just specialize-tools-build`. The wrapper exits 1 solely because
`just no-console-print` reports the same archived originals/main.rs println!
sites at 78/266/284. No suppression or archive edit was made. Validated binary:
`RT/tmp/qk-oracle-host-gates-fa928176a6-v3/xtask`; its checksum verifies.
Local edited-file hashes match the intended host-only oracle source inputs;
the kernel candidate remains an unapplied product patch.

Terra's storage-accounting tool passed five fixtures and measured real historical
native receipts with no schema warnings. The eight-case short batch allocates
2,079,444,992 bytes, and the complete 56-case canonical BF16-auto partition at
fb5ae9ecbc allocates 6,795,898,880 bytes. Its eight long cases each reference about
5,270,298,624 allocated chunk bytes, heavily shared across the store. This makes
178 GiB plausible but is not a current full-suite fit guarantee. The read-only
tool is deployed under RT/inputs; snapshot contents were not modified or deleted.

Sol `st_01a199d8` is implementing only a bounded 60-key current NLL exporter
after reviewing its field mapping. Terra `st_01a199d7` is preparing a CPU-only
full-qualification preflight/printed launch. Actual 406 execution remains gated
on native default identity and authentic four-partition racecheck sidecars.

The first dual-module device waiter (`mon_MJD4NPH8E6E6FR93` / `bash_381`) was
stopped before its output directory or any GPU check existed. Review found
matching poison could hide common unwritten output locations and later
FP64/repeat launches did not cover every output guard. Identified orphaned
remote wrapper PID 3038179 and flock PID 3038190 were terminated and verified
absent. Sol `st_01a199bb` owns both corrections, including distinct-arm poison,
active/inactive work extents, and every-launch guard coverage. Host gate passes
above do not qualify the flawed oracle for device acceptance. Keep the frozen
matrix and current attention/GDN pipelines running independently.

Sol's write-completeness/guard correction is applied and formatted. It compares
active work only, checks unused split workspace against each arm's poison, and
runs raw/null-raw twice with opposite poisons while checking all output guards
and immutable inputs after every launch. CPU rejection fixtures cover common
holes, legitimate poison-valued output, inactive workspace, and each plane's
guard. Linux v4 formatting/check/Clippy/library/CLI test stages passed under
`mon_HTKYBBHVVEM6W2D0` / `bash_388`; supported build and final test counts are
still pending inspection. Separate source review confirms active-work indexing
and complete tail-row stores, not device correctness. Do not reuse v3 device
results or requeue its stopped launcher.

`92e43be29e` records the verified nine-row attention quality only. Terra
`st_01a199d7` now owns a minimal runner family resolver with explicit
BF16_OFF/BF16_AUTO/FP8_OFF/FP8_AUTO overrides, preserving global/per-KV fallback,
plus fixtures and preflight consistency. This is needed because the existing
single global list cannot represent distinct KV/graph trace windows. It must
not admit zero instrumentation or synthetic union coverage.

The revised notes-only NLL exporter and its full integration fixture are now
applied. Four CPU tests pass using installed Python 3.13, including a complete
42-contributing-row to 60-NLL-row export through real comparator and jq checks,
explicit-empty selectors, duplicate identical checksum entries, and rejecting
mutations. Initial fixture failures came from Python 3.9's absent file_digest
and macOS temporary-path canonicalization; the worker fixed only the fixture
root and the tests passed. No real current NLL rows were exported; reference
authenticity and actual token-ID equivalence remain prerequisites.

Source review found no inspected CLI/HTTP input-token-vector output. Parent
verified the pinned scorer retains Engine::tokenize_text symbols and GDB with
Python support. Worker `st_01a199fd` is preparing read-only GDB observation of
its four actual return vectors, stopping its own scorer before inference and
without modifying NInfer code or binaries. Parent inspected emitted ABI at
Engine 0x15be00 and Frontend 0x399380; the observation must validate its argument
and vector bounds, not assume an unverified string-view layout.

`6569e8bb2a` records attention row 10 and the real identical-module CLI rejection.
Attention row 10 NLL changed -0.0117968% over 49,148 targets, with repeatable full
logits and two targets losing more than two nats; maximum domain increase is
0.0209176%. Row 11 and safety/timing remain pending, with default still off.

The direct token observer is deployed and queued with an explicit reviewed ABI
receipt and source-path list. It requires all four actual UTF-8 inputs to match
the copied corpus bytes, then reads bounded returned vectors and compares their
LE-u32 digests with the frozen quality corpus contract. The wrapper holds the
GPU lock throughout. GDB kills only its own inferior after call four and labels
the receipt observer-only, scoring_completed=false. No NInfer source or binary
is modified. Actual token equivalence remains pending this observed result.

Observer local parser checks passed: one valid LE-u32 vector and five malformed
bounds/alignment/size rejections before reading token memory. GDB's architecture
name was independently verified as i386:x86-64 without running the inferior.
Both the observer and corrected QK device gate monitors remain live and waiting.

While the GPU queue runs, Sol `st_01a19a09` owns a bounded offline collector for
the two MTP generation-quality keys from actual matrix receipts, with strict
identity/no-degeneration/repeat checks and no new inference. Terra `st_01a19a0a`
owns a parent-run launcher for the six independent operator checks not included
in the 406 inventory. Neither implementation creates a completed quality row
from missing or failed evidence; neither changes the frozen matrix artifact.

The v4 supported host build completed successfully. Its binary is
`RT/tmp/qk-oracle-host-gates-fa928176a6-v4/xtask`, SHA-256
`b1e76b37ce8b117ad3b7649a1c6319c683623237a96c169bcefd0ab8c6b325df`.
All four local Rust files match remote validated source hashes, and the remote
input checksum inventory verifies. Corrected device gates were requeued under
the monitor above, with a fresh `RT/evidence/qk-device-gates-d712-address-v4-20261102`
output. The v4 wrapper's nonzero exit is solely the unchanged archived
no-console-print finding; no new lint, test, or build failure remains.

`ee95e93034` commits the host-only dual-module oracle plus the corrected poison
and guard fixtures and concise knowledge note. Product kernels remain unchanged;
local git status contains only the preserved unrelated stream-control edits and
`.senpi/`. The 809-line current NLL exporter is still an unapplied notes patch,
under independent Sol review `st_01a199eb`; its existing tests do not yet claim
a complete real 60-row export. Terra `st_01a199e3` is reading original NInfer
reference provenance to distinguish available artifacts from missing source /
build / scorer linkage. Do not fabricate that linkage to make exporter inputs
pass. The family-routing worker remains active.

Reference-provenance discovery found original `inputs.sha256`,
`input-recheck.txt`, six scorer logs and six reports under the pinned-reference
root, but no per-run command or exit-code files. The original scorer executable,
build.ninja and CMakeCache also exist. Parent copied one original report/log and
the input receipts to `/tmp/ninfer-reference-*` for Terra review. Presence is
only a lead: do not treat build.ninja or a successful report as an authenticated
original build/run chain. `st_01a199e3` owns the field-by-field follow-up.

`a4f1377cf7` commits partition-specific racecheck family routing and fixtures.
Integrated Bash syntax, source-aware ShellCheck, runner, selector, and rejection
suites passed. A new remote overlay `inputs/qualification-admission-a4f1377cf7`
was created separately; its runner SHA-256 is
`85ac2643c592302efdf26e12b0f718eb27f38077df8c2112b7ee2dd778ebdba3`.
Active jobs retain the earlier overlay bytes. Native coverage remains pending;
implemented routing does not complete the racecheck task. Terra is updating
the notes-only launcher to select the new overlay and avoid rejecting freshly
reviewed lists solely because their bytes equal an older list.

The six-check launcher was reviewed, deployed, and queued. Parent replayed its
11 retained parser fixtures: both valid omitted/written-plane cases passed and
all nine malformed/failed/guard cases rejected with expected process statuses.
Attention quality has advanced to row 11 control; rows 9/10 comparisons remain
the only completed attention NLL comparisons. No queued GPU receipt is a PASS.

Sol's corrected generation collector passed three parent-run Python 3.13 tests
in 2.077 s. Fixtures now use real full/optimized heads, raw-ID BOS policy,
fixed-output stop, greedy settings, observed input vectors and depth+2 warmup.
It still has no real matrix receipts. Its caller inventory is a consistency
index; original per-attempt process status/command/raw-launch bindings and
external source/build review authenticate the chain, not the act of creating
an aggregate hash file. Do not invent original process transcripts.

Terra `st_01a19a20` is preparing a bounded read-only status index over the exact
current evidence roots. It must report missing/partial/failed/completed from
actual verdicts, never directory presence or counts as a PASS. Active monitors
remain the event-driven continuation channel; do not repeatedly poll them.

Generation inventory wording now explicitly permits a newly computed retained-
file consistency index while requiring original process/command/launch/raw
receipts and external authentication. No collector logic changed after its
passing fixtures. Terra `st_01a19a24` owns the missing nine-process task-smoke
launcher: four pinned fixtures across ours plain/MTP4 and NInfer plain. It must
resolve answer IDs from the hash-bound actual tokenizer, retain every process
exit, and call the result a four-item first-token smoke test, not task accuracy.
It is preparation only and has not launched inference.

Attention NLL now passes rows 9, 10, and 11 with repeatable logits. Row 11
changes overall NLL -0.0238212% over 49,148 targets, three targets lose more
than two nats, and the largest domain increase is 0.0331330%. Default remains
off pending safety and timing. The final comparison is locally retained at
`/tmp/attention-r11-d712-comparison.json` and its note update is applied.

GDN's recovered first memcheck completed its application but exited 3 with
ERROR SUMMARY: 4452 errors, exactly matching 4452 dumped launches. The inspected
log showed launch records rather than Invalid/memory diagnostics. This is not
a pass. Sol `st_01a199bb` owns splitting real verdict runs from separate coverage
dumps in GDN and attention safety launchers; preserve the failed attempt.

Task-smoke inputs no longer depend on a tokenizers package (Carrack lacks it).
Expected single-token answers resolve from hash-bound tokenizer vocabulary.
Parent parser checks passed JSON, embedded-resource, vocabulary and frozen-env
fixtures; the actual nine-process capture is queued above. The compact evidence
index is deployed for bounded snapshots; directory/report counts never qualify
safety or completed full-suite evidence.

`cceedf5d0d` commits all three bounded attention NLL comparisons. The waiting
attention safety chain was stopped before its output directory or GPU work
existed: exact flock 3168986, safety wrapper 3168982, chain 2814965. All were
verified absent. Its monitor exit 255 is intentional shutdown, not a failed
numerical or sanitizer result. Resume corrected safety and timing without
rerunning completed quality after Sol's separate-verdict/coverage fix arrives.
