# mesh-specialize active-item handoff

Revision under qualification: `73a0f342562b524a6e29d3f917a4f34c063a8728`
Branch: `codex/issue-1393-feasibility` (480 ahead / 0 behind `origin`).
Working dir: `/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime`

## DONE 1 - current-tree privacy cleanup (do not touch)

Eight unstaged paths under
`crates/mesh-specialize/KNOWLEDGE/evidence/stream-control-comparison-20261018/`:
7 tracked modified/deleted + `omissions.json` untracked.

- Credential-bearing blob
  `blobs/df8036a78a20ef816303b21f690c47ef3bba92bfc31506896541e6a69b1844c3.gz`
  removed from the current tree; its payload is unavailable here.
- `omissions.json` binds the two local/original journal rows to that one blob.
- 86 originals preserved outside Git; `verify.py` and 22 tamper tests pass;
  independent review `APPROVED_ARCHIVE_ONLY`.
- Git history intentionally still holds the original bytes.

**Do not stage, commit, or push any of these.** They are a deliberate,
separately-reviewed state.

## DONE 2 - item24 gate: independent FP8 control arithmetic

Gate: `xtask specialize fp8-exact-check` (registered `tools/xtask/src/specialize.rs:160`).
Oracle: `crate::projection_reference::linear`, host-only FP64 scalar, from-scratch
E4M3FN decode, no GPU integer-helper reuse. Thresholds unchanged: a case passes only
when `bf16_differences == 0` AND `fp32_differences == 0` AND all outputs finite.

Run on Carrack (`carrack.patio51.com`), GPU 0 RTX 5090 SM120a, service
`ninfer-qwen38.service` stopped for the run and restored (health 200).

```
MESH_SPECIALIZE_FP8_DECODE_TRIAL=0 bundle/xtask specialize fp8-exact-check \
  --ptx bundle/probes.ptx --device 0 --output <new>.json
```

Result: **PASS**, exit 0, `all_passed: true`, 48/48 cases, zero differences,
every case with non-zero output count (18 to 64516 outputs).

Actual per-shape coverage (8 cases/shape), derived from
`crates/mesh-specialize/src/kernels/cuda/fp8_exact_trial.rs:100-113,151-223`:

| tile_rows passed | split_k | kernel | 
|---|---|---|
| 1 | 1 | `fp8_linear_exact` |
| 4 | 1 | `fp8_linear_exact4` |
| 8 | 1 | `fp8_verify_exact` |
| 16 | 1 | `fp8_prefill_exact` |
| 32 | 2 | split-K via `resident_fp8_splitk`, reported as tile 8 |
| 64 | 4 | " |
| 128 | 8 | " |
| 256 | 16 | " |

`tile_rows` and `split_k` are not independent axes: `execute` selects the plain
tile family only when `tile_rows < 32`, and `run` collapses `>=32` to
`(tile_rows/16, tile_rows/16)`. Split-K values therefore cover {2,4,8,16} and
plain tiles {1,4,8,16}. The `256/16` row is labelled, not proven; confirming which
split-K entry actually ran needs a SASS/cubin trace.

### Provenance and deviations

- PTX built at `73a0f3425`: `sha256 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`,
  byte-identical to the 2026-10-17 `recurrence-operands-final` bundle. This is a real
  reproducibility result: that bundle's tree is 739 commits away and is NOT an ancestor
  of `73a0f3425`, yet the nvptx kernel crate compiles to the same PTX.
- `xtask` release binary `sha256 79be2bd03e1c35ddab4e9fbf5b13dad29a825bfa433803d719da7df6fe0dd38b`
- Source: 30,840 files, `source.sha256` verified before the build.
- **Deviation:** `rustup` is not installed on Carrack (only `~/.rustup` toolchains).
  `just specialize-ptx` cannot run as written; the nightly toolchain was invoked
  directly (`nightly-2026-09-25` cargo/rustc, same flags and same perl `.maxnreg 168`
  injection). Recording the deviation rather than patching `just/specialize.just`.
- Evidence root: `/home/ndizazzo/dev/mesh/worktrees/fp8-exact-control-20261019T052018Z./`
  (`run.log`, `source.sha256`, `host-build.log`, `ptx-build.log`, `ptx.sha256`, `evidence/*.json`).

### What this gate does NOT qualify

Model truth, logits, NLL, quality rows, real checkpoint weights (fixtures are
patterned finite codes), throughput, sanitizer coverage, the NVFP4 ladder,
attention, GDN, AB/SiLU/norm/DECODE_NORM/GEMV-head/BF16-KV defaults, MTP, and any
promotion decision. A component pass is not control qualification.

## DONE 3 (ran, did NOT qualify) - item24 native recovery attempt

Entry point: `xtask specialize qwen-stream-verify-check`
(`tools/xtask/src/specialize.rs:64`), warm bundle reused (no rsync, no rebuild).

```
MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_SPECULATION_STOP=none \
bundle/xtask specialize qwen-stream-verify-check \
  --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
  --tokens 1 --depth <1|4> --ptx bundle/probes.ptx --device 0 --output <new>.json
```

Artifact sha256 `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`
(23,719,715,844 B) is the same model `ninfer-qwen38.service` serves.
Service stopped for the run and restored by EXIT trap (`RESTORE_START_EXIT=0`, third
poll 200). GPU 1 RTX 3080 untouched.

`evidence/recovery/exits.log`: `DEPTH=1 EXIT=1 ELAPSED_S=42`, `DEPTH=4 EXIT=1 ELAPSED_S=44`,
`DONE_ALL`. Reports (~110 MB each) preserved, not deleted:
`evidence/recovery/svc-tok1-d1-20261019T054301Z.json`,
`svc-tok1-d4-20261019T054343Z.json`.

### Finding A - hard blocker, recovery gate INVALID (not FAIL)

`same_verify_recovery`:
- `status: "INVALID"`
- `cause: "same-verify gate requires frozen actual accepted0 verify input"`
- `independently_replayable_all_layers: false`
- `passing_arrays_retained: false`, `first_failure: null`, `resources: null`, `retention_error: null`
- `model_quality_qualified: false`, `native_mtp_admitted: false`, `safety_qualified: false`, `performance_claim: false`
- `scope: "selected recurrence/history prefix fidelity and attention KV retention/isolation only"`

**The all-layer state-oracle receipts never executed.** The
`layer{n}/record_projected_rows` comparisons driven by the independent
`gdn_selected_recurrent_reference` were not produced at all, because a synthetic
`--tokens 1` invocation does not supply the frozen *actual accepted* speculative-verify
input the gate demands. So rejection / continuation / EOS / session / row / chunk
receipts are still NOT obtained. Reaching them needs a real speculative serving pass on
Carrack against the matching artifact, with the captured `accepted0` verify input fed
back - a different entry point than this check with synthetic tokens. That run is not
started.

### Finding B - real defect, root cause partially isolated

Two earlier hypotheses are now **dead** (see "Corrections" at the end of this section).

Outer `all_passed: false` is driven by `fold_state_bytes_equal_fresh`, not by oracle
mismatch. In both depths, every non-final fold diverges from a fresh fold on state bytes
while tokens, cursors, per-row freshness and `other_state_bytes_equal` all pass:

| signal | depth 1 | depth 4 |
|---|---|---|
| `per_row_tokens_equal` | all true | all true (staircase 1..5) |
| `cursor_equal` / `gdn_restore_equal` | all true | all true |
| `verify_rows_equal_fresh_tokens` | true | true |
| `replay_token_mismatch` | 0 | 0 |
| `gdn_state_bytes_equal` | [true, false] | [true, false, false, false, false] |
| `kv_committed_bytes_equal` | [true, false] | [true, false, false, false, false] |
| last fold | passes | passes |

Depth 1 row 1 had ~128 `mismatched_regions`: `layers.NN.gdn.recurrent`,
`layers.NN.gdn.history`, plus `attention.k` / `attention.v` on every 4th layer
(03, 07, 11 .. 63). Depth 4 additionally shows `layers.00.gdn.history` at rows >= 2.

### Isolated boundary: divergence tracks rejected-row count, not "last fold"

`fold_case` (`crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check.rs:286-310`)
builds two independent paths off the same `base`: `folded` = record+verify+`fold_gdn(rows)`,
`fresh` = plain `replay(&input[..rows])`, then compares digests bytewise. This is a
legitimate comparison, not a stateful-baseline artifact.

`rows = a + 1` where `a` is the accepted count, and the verify input has `depth + 1`
rows. So `rows == depth + 1` exactly when **zero rows are rejected**. Observed:
passes iff zero rejected rows; fails whenever >= 1 row is rejected, at both depths.
Consistent across all 7 cases (depth 1: rows 1 fail / rows 2 pass; depth 4: rows 1-4
fail / rows 5 pass).

So the precise current claim is: **the record+fold path produces a different GDN
recurrent/history state and a different committed KV state than a plain replay of the
same accepted rows, whenever at least one drafted row is rejected.**

This is the `late record-QKV validity` / `all-layer prefix fidelity` area that
`KNOWLEDGE/optimization-continuation-20261013.md` lists as NOTRUN. Do NOT relabel it as
expected behaviour.

### Severity caveat (must not be dropped)

The divergence is in the `mesh-specialize` staged `stream_forward` path, not necessarily
in the production NInfer MTP path. `same_verify_recovery` reports
`full_ninfer_arithmetic_parity: false`, `source_arithmetic_qualified: false`, and
`native_mtp_admitted: false`; the served model runs a separate
`/home/ndizazzo/dev/oss/ninfer/` implementation. Before calling this a serving defect,
confirm whether NInfer's own speculative path shares this fold implementation.

### Corrections to earlier notes in this handoff

- The "unreconciled index question" is **resolved and was a misreading**. The flat
  `gdn_state_bytes_equal` array and the nested `fold_state_bytes_equal_fresh[i]` objects
  are both indexed by CASE (`a = 0..depth`) but measure **different comparisons**:
  the flat array is `compare(digests(reference), digests(candidate))` at
  `verify_check.rs:246`; the nested one is `compare(digests(fresh), digests(folded))` at
  `verify_check.rs:295`. They are independent measurements and are not expected to agree.
- The idea that committed-KV divergence could be benign because "K/V rows past the
  cursor are never read" (`gdn_record.rs:528-530`) is **dead**. `digests()`
  (`verify_check.rs:198-206`) already scopes K/V regions to committed rows only
  (`past * kv_row_bytes`), so the mismatching KV bytes are inside the committed region
  the contract requires to be correct.

### Finding C - profile caveats observed in the report

`full_ninfer_arithmetic_parity: false`, `source_arithmetic_qualified: false`,
`native_mtp_admitted: false`, embedding `fp8_e4m3 + bf16 row scale`, `kv_dtype: bf16`,
norm schedule `v2` (documented as NOT bit-identical to legacy), decode_norm `wide`.

### Next step for this item

Root-cause Finding B, and build the frozen-accepted-verify entry point for Finding A.
Both need parent-assigned build slots per `crates/mesh-specialize/AGENTS.md`.
The Carrack bundle is warm: `src/` at `73a0f3425`, `bundle/xtask`, `bundle/probes.ptx`
already pinned, so a follow-up can skip the rsync and the host build.

## OPEN - item25 comparison scope, P4/P7/P8/P9

Comparison blockers (completion, TTFT, allocation, warmup, token-ID equality) and the
quality/safety/performance gates remain unresolved. Historical M5 cleanup blocker and
the failed original lifecycle (final exit 1, `restored=false`,
`recovery_needed=true`) are unchanged and were not repaired by the separate recovery
record.
## UPDATE 2026-10-19 — Finding B hypothesis elimination (source-only, no build/run)

New finding entry: `crates/mesh-specialize/KNOWLEDGE/findings/gdn-fold-record-fold-hypothesis-elimination-20261019.md`

TWO hypotheses eliminated by direct source evidence. Do NOT re-derive these.

1. **Gate re-derivation (NInfer's documented drift mode) — DEAD.** All four
   replay/fold kernels (`gdn_replay.rs:213,294,525,543`) take
   `(k, decay, delta, state)` and consume STORED decay+delta. None reads g or beta
   from upstream. `a.decay` is a byte copy of `g.gates[2]` (`gdn_record.rs:427,436`);
   beta is consumed only in the RECORD kernel to form delta (`:162`), which is then
   stored. mesh-specialize already satisfies NInfer's "store gates, don't recompute"
   rule.

2. **FMA vs separate-mul-add pairing — DEAD.** `gdn_record.rs:45-48` binds
   record+replay as one struct; `mode()` (`:328`) returns Fused only when fused
   handles exist AND live recurrence is `gdn_recurrent_ninfer`; record and fold
   always take the pair from the same mode. Decisively, `gdn_recurrent.rs` (production
   non-fused) is bit-identical to `gdn_replay_state`: mul.rn(state,decay) then
   mul.rn(key,delta) then add.rn, same operand order, no FMA.

**Remaining candidate:** what the fold REPLAYS for a partial row set — recorded
k/decay/delta/qkv selection, `rows` plumbing through `plan_fold`/`enqueue_fold`, or
the history rebuild (`gdn_replay.rs:481-503`) — not instruction-level rounding.
Arithmetic analysis says fold should match live at every row count, so the
divergence contradicts that and is the key clue.

**Caveat:** the "passes iff zero rejected rows" characterisation is inherited from
the pre-2026-10-19 run and must be re-verified against the preserved
`evidence/recovery/svc-tok1-d{1,4}-*.json` before further reliance.

**KV half is still a separate defect:** `fold_layer` writes only recurrent+history
(`gdn_record.rs:465,484-492`), never attention K/V, so committed
`attention.k`/`attention.v` mismatches cannot originate in the fold.

NEXT STEP: re-verify the row-count characterisation from the preserved JSON, then
instrument which recorded operands the partial-row fold actually replays vs the
fresh verify's. Nothing was built or run for the elimination work.

## FINDING B RESOLVED (2026-10-19) -- test-specification defect, NOT a product defect

Root cause: the row-count-dependent verify projection schedule.

- `verify_schedule.rs`: `MIN_ROWS=2`, `MAX_ROWS=5`, `SIMT_MAX_ROWS=4`.
  Module doc: FP8 projections at 2..=4 rows use NInfer exact-token SIMT kernels;
  5 rows stay on sliced-K. "The kernels sum in a different order ... so verify
  logits are not bit-identical to baseline."
- `simt_fp8(rows,...)` returns None for rows > 4 and otherwise picks a distinct
  `SimtR*` kernel per exact (width, channels, rows).
- `verify_check.rs:314-319` `replay()`: 1 token -> `forward([token])` (M=1 decode,
  NOT a verify forward); >=2 tokens -> `forward_verify(tokens)`.

So `fold_case` (verify_check.rs:286-311) compares a folded (depth+1)-row verify against
a native rows-row verify. Different projection kernels => different summation order =>
different low-order bits in projections => GDN recurrent/history and attention KV bytes
differ while tokens/cursors/other regions agree.

Passes iff rows == depth+1, i.e. both sides use the same schedule. Confirmed empirically:
constant 127 mismatched regions on EVERY failing case (gdn.recurrent 48, gdn.history 47,
attention.k 16, attention.v 16; the 16 layers with only KV are 3,7,11..63 = the
full-attention layers, which have no GDN regions). Constant count = systematic dispatch
difference, not accumulating drift.

RETRACTION: the earlier "real defect candidate" triage is WITHDRAWN. Fixing this does NOT
qualify the fold. Same-verify recovery gate is still status INVALID
("requires frozen actual accepted0 verify input"); the independent all-layer oracle
receipts (layer{n}/record_projected_rows via gdn_selected_recurrent_reference) have still
never executed. Finding A remains open and is now the ONLY blocker for item24 native
recovery.

Fix options for fold_case (not started): drop rows < depth+1 cases, or hold the verify
schedule fixed across both sides.

Repo files written:
- NEW crates/mesh-specialize/KNOWLEDGE/findings/gdn-fold-state-divergence-root-cause-20261019.md
- UPDATED crates/mesh-specialize/KNOWLEDGE/findings/gdn-fold-record-fold-hypothesis-elimination-20261019.md (SUPERSEDED banner)
Privacy-cleanup paths remain untouched and unstaged; HEAD unchanged.

## FINDING A RESOLVED (2026-10-19): same-verify recovery gate PASS

Gate `same_verify_recovery.status = PASS` at BOTH depths on Carrack warm root
`/home/ndizazzo/dev/mesh/worktrees/fp8-exact-control-20261019T052018Z.`:
- d1: 192/192 required comparisons pass, 1806 comparisons zero not-passed, 48/48
  `layer{n}/record_projected_rows` receipts passed.
- d4: 480/480, 3296 comparisons zero not-passed, 48/48 receipts passed.
- Evidence: `evidence/recovery/finding-a-eager2-d{1,4}-20261019T061334Z.json`
  (110.5 MB / 111.1 MB), log `finding-a-eager2.log`, script `finding-a-eager2.sh`.
- Required env (both!): `MESH_SPECIALIZE_DECODE_GRAPH=off` and
  `MESH_SPECIALIZE_VERIFY_GRAPH=off`, plus `MESH_SPECIALIZE_SPECULATION=off`,
  `MESH_SPECIALIZE_SPECULATION_STOP=none`, and the 106-token STORY prompt fixture
  (must match `recovery/request.rs:5-13`). DECODE-only off still fails admission.
- Earlier WRONG diagnosis: "needs a real speculative serving pass / new entry
  point". Never true. `request.rs:28-56` is a frozen fixture check; same command,
  STORY tokens.
- Service restored (health 200, GPU0 30245 MiB, GPU1 untouched).

Key insight for the CHAIN: `MESH_SPECIALIZE_VERIFY_GRAPH=off` is what unblocks
admission; the STORY prompt makes `cases[0]` match the frozen fixture.

Remaining after this:
1. fold_case test-spec defect (rows<depth+1 compares different verify schedules)
   — root-caused in `KNOWLEDGE/findings/gdn-fold-state-divergence-root-cause-20261019.md`,
   fix options: drop rows<depth+1 cases OR pin verify schedule; not started.
2. Outer `all_passed:false` remains solely from that defect; gate PASS is scoped to
   recurrence/history prefix fidelity + attention KV retention/isolation.
3. Item25 comparison scope + P4/P7/P8/P9 quality/safety/performance gates open.
4. Claim stamps (`native_mtp_admitted` etc.) are literal false constants in
   `native_mtp_report.rs:24-31`, `recovery/report.rs:203` — not measurements.

Findings written: NEW `KNOWLEDGE/findings/same-verify-recovery-gate-pass-20261019.md`;
pointer appended to `same-verify-recovery-20261017.md`.

## FOLD + CASE-LEVEL FIX COMPLETE — qwen-stream-verify-check PASSES end-to-end (2026-10-19)

Both defects were test-specification defects (documented schedule divergence), fixed in
`verify_check.rs` with invalidation-based gating (byte facts always recorded; enforcement
at same-schedule points only):

1. `fold_case`: `schedules_coincide = rows == input.len()`; file sha at that stage
   `f1103267...`; rerun `foldfix-d{1,4}-20261019T064032Z.json` (xtask `44c680c2...`) had
   all fold entries passing but exit still 1 (case-level driver remained).
2. `case()`: `state_schedules_coincide = a == 0`; byte equality enforced only at `a == 0`
   (replay = M=1 decode, same dispatch as reference). File sha `39f174f3...`.

Carrack final rerun (xtask rebuilt from `39f174f3` → sha
`955fc76e8632937a7325613fbf672eceafd2fdb886e9cf862b7af27031b42407`; PTX unchanged
`0dd8e1fd...`; same env + STORY):
- `evidence/recovery/foldcase-d{1,4}-20261019T065315Z.json` — BOTH depths exit 0,
  `all_passed: true`, `error: null`.
- Case byte facts: `a == 0` → coincide true, nmis 0; `a >= 1` → coincide false, nmis 128
  recorded, passed. Fold: coincide true/nmis 0 at full acceptance, else recorded.
- Recovery gate PASS: 192/192, 480/480; 1806/3296 comparisons zero not-passed;
  48/48 `layer{n}/record_projected_rows` receipts.
- Service restored (health 200, GPU0 30245 MiB, GPU1 16 MiB untouched).

Historical confirmation of the regime change: `evidence/stream-verify-graph-20261005/verify-vgb-off-20261005-k/depth4.json`
(exit 0) ran `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline` + exact/vector16 family; all fold
entries AND all cases had nmis 0. Exact-family FP8 kernels are layout-invariant; the
ninfer schedule is documented non-bit-identical (verify_schedule.rs; stream-verify-small-t.md).

Remaining open (unchanged):
1. Item25 comparison scope (completion/TTFT/allocation/warmup/token-ID) + P4/P7/P8/P9
   quality/safety/performance gates.
2. Claim stamps remain literal false constants (`native_mtp_report.rs:24-31`,
   `recovery/report.rs:203`); `full_ninfer_arithmetic_parity/source_arithmetic_qualified/
   native_mtp_admitted/model_quality_qualified/safety_qualified/performance_claim` are all
   still unqualified — do not claim them.
3. Coverage limits to keep stating: no decode-vs-verify byte oracle at `a >= 1` or
   rows<depth+1 (would need a step-by-step fold replay harness); the `256/16` split-K row
   label in fp8-exact-check was never SASS-proven.

Local tree: HEAD `73a0f3425`, index EMPTY. Modified-unstaged: `verify_check.rs` (both fixes),
`same-verify-recovery-20261017.md` (pointer), 7 privacy M/D under
`KNOWLEDGE/evidence/stream-control-comparison-20261018/`. Untracked: `omissions.json`
(privacy — never stage/commit/push), `gdn-fold-state-divergence-root-cause-20261019.md`,
`gdn-fold-record-fold-hypothesis-elimination-20261019.md`, `same-verify-recovery-gate-pass-20261019.md`.
