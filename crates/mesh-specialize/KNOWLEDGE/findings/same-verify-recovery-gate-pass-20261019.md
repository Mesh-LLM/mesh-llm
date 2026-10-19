# Same-verify recovery gate: PASS at depth 1 and 4 with the frozen fixture and eager execution

Status: **PASS (selected recurrence/history prefix fidelity and attention KV
retention/isolation only)**. Resolves Finding A from the item24 native-recovery
run. Does not resolve the fold-test specification defect in
`gdn-fold-state-divergence-root-cause-20261019.md`, and does not qualify model
quality, native MTP admission, safety, or performance.

Evidence root (Carrack, `/home/ndizazzo/dev/mesh/worktrees/fp8-exact-control-20261019T052018Z.`):
`evidence/recovery/finding-a-eager2-d1-20261019T061334Z.json` (110,521,537 B),
`evidence/recovery/finding-a-eager2-d4-20261019T061334Z.json` (111,057,837 B),
log `evidence/recovery/finding-a-eager2.log`. Mesh-specialize revision
`73a0f342562b524a6e29d3f917a4f34c063a8728`, device 0 RTX 5090 SM120a, PTX sha256
`0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`, xtask sha256
`79be2bd03e1c35ddab4e9fbf5b13dad29a825bfa433803d719da7df6fe0dd38b`, artifact
`/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` (23,719,715,844 B).

## Command and environment

```
MESH_SPECIALIZE_SPECULATION=off \
MESH_SPECIALIZE_SPECULATION_STOP=none \
MESH_SPECIALIZE_DECODE_GRAPH=off \
MESH_SPECIALIZE_VERIFY_GRAPH=off \
  ./bundle/xtask specialize qwen-stream-verify-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens <STORY, the 106-token fixture from recovery/request.rs> \
    --depth <1|4> --ptx bundle/probes.ptx --device 0 --output <new>.json
```

`--tokens` is the 106-token STORY fixture that `recovery/request.rs:5-13` pins.
Both graph variables must be `off`: `stream_forward.rs:296-323` consults
`decode_graph::current()` (`MESH_SPECIALIZE_DECODE_GRAPH`, `decode_graph.rs:22`)
and `verify_graph::current()` (`MESH_SPECIALIZE_VERIFY_GRAPH`,
`verify_graph.rs:30`) independently, and admission rejects any graph capture.

The service was stopped to free GPU 0 and restored by the script's EXIT trap.
Restore verified: health poll `http://127.0.0.1:1235/health` returned 200, GPU 0
back to 30,245 MiB, GPU 1 (RTX 3080) untouched at 16 MiB throughout.

## Observed

`sweep_verify_recovery.status = PASS`, `cause: null`, `first_failure: null`,
`retention_error: null` at both depths. The independent per-layer oracle
receipts (`layer{n}/record_projected_rows`, derived from
`gdn_selected_recurrent_reference`) executed for the first time.

| depth | required | attempted | pass | fail | NOTRUN |
|---|---|---|---|---|---|
| 1 | 192 | 192 | 192 | 0 | 0 |
| 4 | 480 | 480 | 480 | 0 | 0 |

- depth 1: `comparisons` length 1,806, zero entries not passing; 48/48
  `record_projected_rows` receipts `passed:true`. Example
  `layer0/record_projected_rows`: bytes 40,960, sha256
  `59fd0e02f4e094b109cab29d886f08647c9a4293fa48a161ecbf7b3acda5c9c6`,
  `actual == expected`.
- depth 4: `comparisons` length 3,296, zero not passing; 48/48 receipts passed.
  Example `layer0/record_projected_rows`: bytes 102,400, sha256
  `ecacebb6768949fd13e87a2cb0008850b742a19ae92621ef7804854b566ba4`.
- `fold rejection immutable state` ran 3× (depth 1) and 6× (depth 4) with no
  state or cursor mutation recorded.
- Comparison groups present at both depths: U 386, R 130, C 128, 48 per-layer
  groups ×14 entries, `fold rejection immutable state`, `fold1..fold5`,
  `prefix1` (192 depth 1; 192/192/192/192/160 depth 4), `regenerated endpoint`
  128/512, `regenerated` 512 (depth 4), `regenerated hidden`/`exports`/
  `defined_record_hashes` 1 (depth 1) / 4 (depth 4).

## Why the earlier run was INVALID

`finding-a-d{1,4}-20261019T060724Z.json` (no graph variables) and
`finding-a-eager-d{1,4}-20261019T061127Z.json` (only
`MESH_SPECIALIZE_DECODE_GRAPH=off`) both stopped at admission with
`cause: "recovery gate requires effective eager execution"`, history NOTRUN
192/480, attempted 0. Pinning `MESH_SPECIALIZE_VERIFY_GRAPH=off` as well is the
difference. The **Finding A diagnosis in the earlier plan was wrong**: the gate
does not need a live speculative serving pass. `recovery/request.rs:28-56`
`admit` is a frozen fixture check against the report's own `cases[0]`, satisfied
by running the same registered command with the STORY prompt. No new entry point
was required.

## What PASS does and does not mean

Claim stamps: `passing_arrays_retained:false`,
`independently_replayable_all_layers:false`, `native_mtp_admitted:false`,
`model_executable:false`, `source_arithmetic_qualified:false`,
`timing_claim:false` are literal constants, not measurements
(`recovery/report.rs:203`, `tools/xtask/src/specialize/native_mtp_report.rs:24-31`,
`verify_check.rs:414-457`). The outer report still exits 1 with
`all_passed:false`, driven solely by `fold_state_bytes_equal_fresh` at
`rows < depth + 1` — the test-specification defect root-caused separately. The
gate PASS covers selected recurrence/history prefix fidelity and attention KV
retention/isolation under the frozen fixture at the pinned revision, and nothing
else.

## Remaining

- Fold-test specification defect: fix `fold_case` (drop `rows < depth+1` cases
  or pin the verify schedule across both sides), then re-run.
- `same-verify-recovery-20261017.md` line 137 "NOTRUN. Item24 and native
  recovery qualification remain open." predates this receipt.
- Item25 comparison scope, P4/P7/P8/P9 quality/safety/performance gates remain
  open.
