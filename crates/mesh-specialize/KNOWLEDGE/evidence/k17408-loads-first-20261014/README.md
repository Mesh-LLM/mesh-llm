# K17408 loads-first qualification

- Identity: xtask SHA-256 `3b13643ada2d9292f8cd7f31e71017d77b7e77111a6a813a891416cdc52f90b0`; probes.ptx SHA-256 `08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`.
- `operator-a/`: normal 128/128 and memcheck clean; runner exit failure retained.
- `operator-b/`: repaired-runner synccheck and racecheck clean.
- `quality-a/`: identity 12/12 and short-window score; long-window score not run.
- `pairs-a/`: seven AB/BA pairs with invalid mtp0 cells; report gate failed.
- `pairs-b/`: repaired harness, mtp0 regression reproduced, mtp4@512 parity; report gate failed.
- Root scripts and `k17408-tools-b/`: runner, quality/pair scripts, and harness fixes.
- Verdict: REJECTED as default; retain `MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN` as opt-in.

Skipped: `bundle/xtask`, `bundle/probes.ptx`, source/build tree, large archive files,
`inputs/`, `.pgid`, GPU-process CSV/text snapshots, and score `.scores.bin` files.
No selected receipt exceeded 200 KB; raw JSON/log receipts below that limit were kept.
