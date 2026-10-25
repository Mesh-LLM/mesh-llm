# Restore the promoted verify fused-GDN default

The October 12 commit `3bf61a6f48` intentionally changed the
`MESH_SPECIALIZE_VERIFY_FUSED_GDN` parser, test and documentation to default on.
Its process reader still returned false directly for `VarError::NotPresent`,
bypassing that parser. Unset and explicit on therefore executed different paths
while the parser-only default test passed.

`resolve_verify` now maps absence through the same parser as explicit values.
The regression test supplies actual environment-result variants: absence, on,
off, invalid empty text and non-Unicode error. Native Linux execution passed all
five owning module tests. Explicit off remains available; no kernel changes are
part of this repair.

Real FP8/eager checks on the original 2047-row failing input establish that
explicit on makes ordinary and speculative 16-token continuations agree for
both fresh and retained storage, with Run and Skip equal. The 8192-row,
256-output retained/fused case still diverges at token 100, so this repair is
not represented as complete speculative correctness. The independent report
gate now refuses `all_passed` when ordinary IDs differ, even if its own verify
chain and cursors are internally consistent.

Current same-KV off/on/repeat scoring is running at context 512, stride 256,
49,148 targets. The completed off control has mean NLL 1.6147444441640686 and
contains real full-logit hashes and dispatched verify counters. Candidate and
repeat must finish, compare under the established gate and satisfy the requested
stricter overall +0.1% bound before this is treated as current-stack qualification.
The historical promotion's quality result is corroborating context, not a
replacement for this run. Current long context, generation and safety gates
remain separate and incomplete.

The off/on/repeat quality batch has now passed all eight comparator gates on
49,148 targets. Candidate mean NLL is 1.6145000908682987: -0.01513% relative to
the off control and -0.39233% relative to pinned same-KV NInfer. Every domain
improved, the >2-nat tail-loss fraction is 0.0000203467 (below 0.001), and all four
full-logit hashes match the repeat. The NInfer protocol join is VALID. The
requested stricter overall +0.1% bound passes independently of the comparator's
older +0.5% control threshold. Native result: `VERIFY_FUSION_QUALITY_EXIT=0`.
This closes this short-window quality gate, not the remaining long-context,
ordinary/speculative identity, generation or safety requirements.

Parent independently replayed the completed raw score records through the
repository comparator locally against the pinned report: PASS, all eight rows,
same stricter bound and target count. The input binary/PTX hashes and per-stream
full-logit hashes are retained with the raw reports. No threshold was changed.

The actual fresh-process default proof also passed: unset and explicit on both
produced the same ordinary/speculative 16 IDs on the original 2047-row input;
explicit off reproduced the retained failure at index 7. `run-default-proof.sh`
verified all three process exits and compared the two passing ID vectors. Parent
read all three saved receipts. `DEFAULT_PROOF_EXIT=0` records the expected
PASS/PASS/FAIL pattern, not a claim that the off behavior is correct.
