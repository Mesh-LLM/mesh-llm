# Default-policy racecheck trace collection on the current product (2026-11-06)

The four stack racecheck rows (`stack-sanitizer/{bf16,fp8}/{off,auto}/racecheck`) need a reviewed,
full-launch family list per partition. Those lists are built from a trace collection: nsys, an unfiltered
memcheck launch dump and offline SASS, each with a CPU replay. Collecting these on the current product
(xtask e637d1d8, PTX 90182bee, RTX 5090) exposed three collector defects and two validator defects.
None of them is a product fault.

## Collector defects

| Attempt | Failure | Cause and fix |
|---|---|---|
| bf16/off v1 | trace step `group_remained` | The supervisor checked the process group before the nsys helpers had retired. The retirement supervisor (`af9993f9`) waits for descendants to exit cleanly, then reaps them. |
| bf16/off v2 | globaldump rc 3, `ERROR SUMMARY: 31642 errors` | With `--dump-kernel-launches`, compute-sanitizer 2026.3 counts every dumped launch as an error (31642 errors = 31642 Launch records, 0 diagnostics). The collector now runs a clean `globalverdict` memcheck without the dump. It accepts the dump only through an inventory contract: errors must equal all well-formed Launch records, with no diagnostic line. |
| bf16/off v3 | globalverdict native `all_passed=false` (`layers.20.gdn.recurrent`) | Known memcheck-only Run/Skip drift (memcheck-state-drift-20261031.md). The rule is the 2026-10-31 decision already used by `run-qualification.sh` `stack_safety`: a waiver needs the exact drift error, unchanged token IDs that equal the plain trace run's IDs, and a written record. |
| fp8/auto v4 | waiver never ran | `collect_command` was not captured under `set -e`, so exit 1 aborted the script before the waiver check. Collector v4 (`ea6c5063`) captures the exit and admits rc 1 only through a recorded drift waiver. I checked this against the real failed receipts. |

## Results (all retained under `$RT/evidence`)

| Partition | Root | Status | Launches = dump errors | Kernels | SHA256SUMS |
|---|---|---|---|---|---|
| bf16/off | coherent-race-trace-bf16-off-polaris-20261106-v4 | 0/0/0 | 31642 | 74 | 49c19fca |
| bf16/auto | coherent-race-trace-bf16-auto-polaris-20261106-v4 | 0/0/0 | 31642 | 77 | d5060404 |
| fp8/off | coherent-race-trace-fp8-off-polaris-20261106-v4 | 0/0/0 | 31706 | 76 | 04eab40c |
| fp8/auto | coherent-race-trace-fp8-auto-polaris-20261106-v5 | 0/0/0 | 31706 | 79 | c9af85a6 |

In every passing root:
- the only exit-3 records are the expected dump exits;
- no drift waiver was needed;
- the service, container and ComfyUI snapshots are unchanged;
- the owned caches are removed.

Each run took about 480 s. The drift appeared in 2 of the 6 memcheck verdict runs.

## Validator defects (v8 runner overlay)

`fresh_family_inventory.py` required each family's coverage dump to report `0 errors`. Under the pinned
coverage argv that is impossible for any family with launches, and v8 was only ever tested on synthetic
fixtures. It also required a passing memcheck coverage receipt, which contradicts the drift decision.

The v9 overlay (`qualification-coherent-runner-v9`) is a byte copy of v8 with four files changed:
- **`fresh_family_inventory.py` (`6ac635de`)**
  - The error count must equal all Launch records, filtered ones included. The filtered GDN run had 4452 errors for 4452 dumped launches.
  - The memcheck coverage receipt can carry the drift only if that family's racecheck receipt is strict.
  - Exits must be 1/1, and the replay verdict must be the recorded-failure verdict that xtask actually emits.
  - Each observation is flagged `memcheck_identity_drift`.
- **`fresh_admission.py` (`c608f8c8`):** applies the same waiver to the coverage receipt only, and only when the inventory flagged drift. The racecheck receipts and `check.py` are unchanged.
- **The two matching test files.**

On Carrack Linux all 20 trust hashes verify and the selector contract harness passes. The validator suites pass: inventory 25, admission 33, plus check, coherent_product, nsys, reuse and sass. Running the real replay on a real drifted receipt gives exit 1 with `recorded boundary qualification failed`, exactly the result v9 requires.

## Remaining

The four independent partition reviews (family lists, alignment, three judgment documents) are still to
come. So are the family collector v3 (the same drift-exit capture for the coverage step), the per-family
racecheck runs, the requests and `fresh_admission`. Until the reviews are done, no family list or
racecheck verdict exists for the current product.
