# split-streamfwd: move the StreamForward execution report out of stream_forward.rs

Base: HEAD 10b58ef823 (worktree /tmp/zsplit, detached; no commits or index changes in the main worktree).
Patch: `.omo/notes/split-streamfwd.patch` (relative to HEAD, `git apply` it).

## What moved

`StreamForward::report()` (the JSON execution-report assembly, 150 lines) moved verbatim from
`crates/mesh-specialize/src/kernels/cuda/stream_forward.rs` into the new
`stream_forward/execution_report.rs` as `impl StreamForward<'_, '_, '_> { fn report }`.

The only non-move edits:
- `mod execution_report;` added to the module list in `stream_forward.rs`.
- `use serde_json::{Value, json};` dropped from `stream_forward.rs` (only `report` used it) and
  added to the new module, along with the `super::` imports `report` needs.
- Visibility changed from `pub(super)` to `pub(in crate::kernels::cuda)`, which is the same set
  of callers as before: `pub(super)` in `stream_forward.rs` meant `crate::kernels::cuda`.

The body has no logic changes. Checked by diffing the deleted lines against the new module's
`impl` body: the only differences are the import line and the visibility.

## Line counts

| File | HEAD | HEAD+split | HEAD+split+devprop |
|---|---|---|---|
| stream_forward.rs | 1004 | 853 | 861 |
| stream_forward/execution_report.rs | n/a | 171 | 171 |

## devprop.patch

`.omo/notes/devprop.patch` applies cleanly on HEAD+split with both `git apply --check` and
`git apply --3way --check`. Its `stream_forward.rs` hunks are all outside the moved block, so
there is no `devprop-on-split.patch`.

## Gates

Gates ran on Carrack under `flock /tmp/mesh-specialize-build.lock`, with
`CARGO_TARGET_DIR=$RT/tmp/target-zsplit`, using the script `$RT/helper-zsplit-gates.sh`. Logs are in
`$RT/helper-zsplit-gates/` (`status.log`, `<tree>-{fmt,test,clippy}.log`, `ptx.sha256`), and
copies are in `.omo/notes/split-streamfwd-gates/`. All gates passed (`ZSPLIT_GATES rc=0`):

| Gate | HEAD+split | HEAD+split+devprop |
|---|---|---|
| `just with-lld cargo fmt --all --check` | rc=0 | rc=0 |
| `just with-lld cargo test -p mesh-specialize --lib` | rc=0, 1843 passed, 0 failed, 1 ignored | rc=0, 1852 passed, 0 failed, 1 ignored |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | rc=0 | rc=0 |

The 9 extra tests on the devprop tree are the ones devprop.patch adds: 2 in suffix, 4 in
verify_device, and 3 in device_proposal.

PTX is unaffected. The patch touches no file under `crates/mesh-specialize/kernels/`. The NVPTX
crate was built for `sm_120a` from both HEAD and HEAD+split, and the two outputs are
byte-identical (`cmp` is clean; both have sha256
`ab81388efa1ae224a651dcf4718981be663e581f8038e3720fda41e82a2a1e66`, see `ptx.sha256`).

## Proposed commit message

```
refactor(mesh-specialize): move the stream forward execution report into its own module

stream_forward.rs had grown to 1,004 lines, over the crate's 1,000-line limit.
StreamForward::report() assembles the JSON execution report (arena plan, selected
schedules, resolved kernels, per-forward transfers) and is separable from forward
execution, so move it verbatim into stream_forward/execution_report.rs.

No behavior change: the body moves unchanged, the visibility stays crate::kernels::cuda,
and no NVPTX source is touched (PTX is byte-identical). stream_forward.rs is now
853 lines.

kb: none (pure source move, no behavior or evidence change)
```
