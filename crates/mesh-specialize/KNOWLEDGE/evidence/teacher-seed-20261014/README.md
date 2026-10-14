# Teacher seed qualification receipts, 2026-10-14

This archive records item 14, qualifying MTP teacher seed into slot 0 on
Carrack. `qualification-a/` contains the run manifest, per-cell identity and
timing receipts, sanitizer scope/qualification reports and logs, aggregate
reports, cleanup, and task exit. `qualification-a-launch-abort/` preserves
the earlier failed launch receipt. `qualification-a.console.log` and
`teacher-qualification-a.sh` retain the runner output and command script.
`build-result.json` records the local build result; `hashes.txt` records bundle
hashes; `tests/` has the unit test logs and result summary.

## Result and decision

- Selector: `MESH_SPECIALIZE_MTP_TEACHER_SEED=off|on`, default `off`.
- Built xtask `acab92e5…`, PTX `f1b02ffb…`, from staged tree
  `18d16bf43274918db01e1ae2004e3609c4b68bfe`.
- Unit tests: 24 passed, 0 failed, 1 ignored.
- Identity: 8/8 passed across MTP1/MTP4, BF16/FP8, pg19-512/wiki-2k, 256 IDs
  per cell.
- Synccheck: graph/eager, cap 4096, 0 errors.
- Racecheck: graph/eager, cap 1024, 0 hazards, no OOM. Filter was
  `--kernel-name regex=native_mtp|proposal|accept|verify`; 25 PTX entries
  matched. This filtered scope does not prove full-model race freedom.
- Timing: 7 AB/BA pairs, 56 valid samples, gate parity in all 4 cells
  (`GATE_EXIT 0`). Runner classified parity as `timing_gate FAIL`, giving
  console exit 1. MTP4 ON/OFF ratios were 1.000767 (512) and 1.000393 (2048),
  flagged `improvement_supported`, but neither cell showed a gate gain. No
  material gain is claimed; acceptance was identical OFF/ON.
- Services restored; health returned 200.
- Decision: do not promote teacher seed; keep it opt-in, default off.
- Separately accept the default-path fail-stop completion repair: drain failure
  exits 70, and the guard covers every `TokenMode::uses_chain`, including
  default `HostSeedDeviceSuffix`. Five fatal child-process tests passed.

The initial launch abort is retained. Its `PATH` omitted
`/usr/local/cuda/bin`.

## Exclusions

`.pgid` files, `.bin` files, and input token text dumps under `inputs/` are
excluded. Files over 5 MB are excluded. Nothing else was omitted from the
requested receipt directories, console, runner, build result, hashes, and test
logs. The resulting evidence tree is approximately 5.2 MB, below the 40 MB
limit.
