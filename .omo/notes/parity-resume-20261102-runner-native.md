# Current-artifact identity runner native proof

The worker-authored `.omo/notes/current-identity-diagnostic.sh` was run against
the sealed current-source baseline, not merely syntax-tested. It preserved the
known failing native status and the frozen ordinary/speculative vectors.

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
R=$RT/tmp/ulw-resume-20261102.sg9xp3
RUNNER_E=$RT/inputs/qualification-admission-a4f1377cf7 \
IDENTITY_CANONICAL=off \
bash "$R/inputs/current-identity-diagnostic.sh" "$RT" \
  "$R/baseline-bundle-916abf98d/xtask" \
  "$R/baseline-bundle-916abf98d/probes.ptx" \
  "$RT/evidence/identity-current-baseline-polaris-20261102-0635"
```

Monitor mon_3R59VZFX6HW8R1WM/bash_51 captured actual exit 1. Original
`exit-code.txt=1`, `runner.exit-code=1`, `postcheck.exit-code=0`. Native
`all_passed=false`, error `ordinary/speculative continuation mismatch`, first
history mismatch `layers.00.gdn.history/byte 1718: 229 != 228`. Ordinary and
speculative vectors match the respective frozen default vectors in the
identity-controls note, including ordinary index14=20438 versus speculative1248.
The runner did not convert failure into success.

All input hashes rechecked, including executable, PTX, model, prompt, runner,
script and case. Service/container/comfy snapshots were identical. Final lock
and compute-process inventories were empty. The parent removed only this new
root's nonsymlink `tmp`, `cuda`, and `cache`, verified absence, and rechecked the
native report present. Report SHA-256 is
`f94d829dd2a5b4c3cf54b2a9269db66031a665e881b7dff0b0a285923fa6358e`;
inputs manifest SHA-256 is
`1b889ae27ee539fb162890530403ece3a83bc50dff38d39e0d96ae2764e2522d`.

The queued runner was the 5,010-byte original explicit-artifact version. The
later candidate-admission version was staged under a different immutable name,
`current-identity-gdn-diagnostic.sh`, so no running input was overwritten. Both
versions passed Bash syntax and ShellCheck 0.11 without suppressions. A real
malformed `IDENTITY_GDN_CANONICAL_INPUT=invalid` CLI invocation exited 2 before
path/GPU access. Bash LSP was unavailable; no LSP success is claimed.

## QK safety yield

To prioritize the correctness blocker, parent stopped only the owned QK safety
wrapper at a completed tool boundary. The monitor's authoritative exit is 143.
The root `qk-safety-polaris-20261102-0622` retains zero-exit dual/default oracle,
memcheck and synccheck native reports. Both completed tool logs say
`ERROR SUMMARY: 0 errors`, and their unchanged dual validators passed. The
racecheck/inventory branches are incomplete. No full safety PASS follows.

The shutdown trap wrote `runner.exit-code=0` despite SIGTERM. That field is
not accepted as successful completion; the original signal exit and missing
required branches remain explicit. No receipt was overwritten. Completed
memcheck and synccheck report SHA-256 both equal
`f60d79c6208ff9d8b4b3cbda28d7343ffb67eec4fdf71602de4d6fcca4bac247`.
The retained manifest SHA-256 is
`4627b5e544cafce606ccccdbb7c85ffdbf33940244440301a8be9932b6f86358`.

Owned wrapper PID3531025 was verified absent, and no old QK sanitizer remained
before the baseline acquired the sole GPU lock. Parent removed only that new
safety root's disposable `tmp`, `cuda-cache`, `cache`, and `python-cache`, checked
absence and retained both completed native reports and manifest. No service
was changed. Remaining QK safety must resume through fresh evidence, not by
relabeling this interrupted root.

`kb: none`: operational launcher and bounded native evidence, no product default
or kernel promotion.
