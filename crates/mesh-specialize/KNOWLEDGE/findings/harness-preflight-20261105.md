# Harness preflight tool (`.omo/notes/harness-preflight.sh`), 2026-11-05

Status: tooling for native-run harnesses; CPU/local only, nothing run on Carrack. Base: HEAD 6549ee737a plus working-tree changes.
Checks before a long GPU run: argv-size overflow in shell scans, producer/validator field agreement, must-be-new outputs, pinned-input hashes,
and wall-time budget (`--durations`: 6838/7200 s WARN, over deadline FAIL).

## MEASURED
- `python3 -B test-harness-preflight.py -v`: 9 tests pass. `bash -n` and shellcheck clean.
- Static argv scan of the real collectors found an ARG_MAX bug at `pending-eager-sanitizer.sh:129` (rc 1); `pending-eager-sanitizer-v2.sh`,
  `fork-memory-full-boundary.sh` and `coherent-current-full224-replay.sh` scan clean.
- Evidence: `.omo/notes/harness-preflight-qa/` (`unittest.log`, `real-scan.json`, `real-scan.stderr`, `lint.log`, `st_01a1a9c5-manual-qa.md`).

## Limitations
Static checks only; a clean scan does not prove a run will fit memory, time or ARG_MAX on Carrack. The v1 script bug is reported, not fixed here.

## Missed defect (found later, 2026-11-05)
`pending-eager-sanitizer-v2.sh` scans clean but still fails its final inventory: the collector exports `TMPDIR=$OUT/owned-cache/tmp`,
`collect_finish` removes the owned cache, then calls `mktemp`, which GNU coreutils 9.12 fails on the deleted directory. The
current224 native root closed with `original_exit=0 postcheck_failed=1 final_exit=2` and no `SHA256SUMS` although all 224 cases
passed. Fixed in `pending-eager-sanitizer-v3.sh` (`list=$(TMPDIR=/tmp mktemp)`), with a Linux test that reproduces the v2 failure.
The preflight has no check for a temporary directory under a path the script removes; add one before relying on it again.
