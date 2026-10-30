# Core qualification on committed HEAD fb5ae9ecbc (2026-10-29)

Carrack GPU0 RTX 5090. `run-qualification.sh` (committed at 785cdf8fb1) with the
256 core rows of `RT/inputs/qual-int-rows.txt`, `BOUNDARY_TARGET_ARITHMETIC=on`,
bundle head-bundle-fb5ae9ecbc (xtask 3044085e5cf54bd5..., PTX
6f6fce4c6b76e146...). Evidence root `/data/parity4-evidence-20261025/qualification-core-head-fb5ae9ecbc`.

Result: 256/256 selected rows passed, 0 failed.
The other 150 rows (sanitizers, stack sanitizer, quality, generation,
operator checks) were not selected and are reported `unrun`; the runner exits 1
because unrun rows count as not passed.

Notable rows:
- `boundary/fp8/auto`: 56/56 cases pass, including case 54 (32767 tokens,
  retained_fused, depth 1), which raised Xid 13 in batch b
  (qualification-integration-core-b-20261029, pre-commit fp8-r80 xtask). No new
  Xid in dmesg. Also clean in 55-case one-process replays (plain, verify-graph
  off) and the 3-case memcheck replay on HEAD bundles. Not reproduced.
- `eos/*/midround`: pass with the discovered short prompt (785cdf8fb1); they
  could not pass in batch b.

Batch b for comparison: 193 pass, boundary/fp8/auto aborted, eos midround gap.
