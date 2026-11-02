# PDL verify scope as the default (`MESH_SPECIALIZE_PDL` unset = `auto`), 2026-10-31

Base: HEAD `a8f0018ee2`. Patch: `.omo/notes/pdlv-auto.patch` (`git diff --binary a8f0018ee2`, 56
files, +1075/-118, sha256 `5ee24904...93aba8`). Apply it with `git apply`. Work tree: `/tmp/zpdlv`
(detached worktree, nothing committed). Carrack tree: `RT/helper-pdlv-auto` (HEAD archive plus the
patch). Bundle: `RT/helper-pdlv-auto-gates`. No GPU work was run.

## Rebase notes

- `pdlv-combined-from-head.patch` was applied with `patch -p1` to a fresh `a8f0018ee2` worktree,
  minus two file sections:
  - `KNOWLEDGE/findings/pdl-draft-20261030.md`: dropped. HEAD's version (11cb929f5c, the
    REJECTED draft result) is kept byte for byte, which was checked with `cmp` against the
    unpatched archive on Carrack.
  - `src/kernels/cuda/stream_forward.rs`: ported by hand. Hunk 1 (`report["pdl"] = ...`) was
    inside `report()`, which 2b1543595a moved to `stream_forward/execution_report.rs`. It now
    sits there at `execution_report.rs:70`. Hunk 2 (the `PdlVerifyScope` guard on
    `Head::EveryRow`) is at `stream_forward.rs:502`. Its context had shifted after the split and
    the devprop change, but the code is identical.
- Every other section applied cleanly. The leftover `kernels.rs.orig` (offset fuzz) was removed.
- File sizes: `stream_forward.rs` 862 lines. `driver.rs` grew to 1016 lines after the patch and
  the Auto wiring, so its `#[cfg(test)] mod tests` moved verbatim (re-indented only) into the new
  `cuda/driver_tests.rs` via `#[path]`, which brings `driver.rs` to 954. No touched source file
  is 1000 lines or longer.

## Auto design

The pattern is the same as `MESH_SPECIALIZE_DEVICE_PROPOSAL` (`kernels/device_proposal.rs`): unset
means `Auto`, the literal value `auto` is rejected, explicit values stay strict, and the
selection is process-fixed in a `OnceLock`.

| Piece | Where (in `/tmp/zpdlv/crates/mesh-specialize/src/kernels/`) |
| --- | --- |
| Module docs (Auto semantics) | `pdl.rs:1-11` |
| `Mode::Auto`; unset parses to `Auto` | `pdl.rs:22`, `pdl.rs:29` |
| `permits` (draft/capture): `Auto` is false, so it never enables the draft chain or other captures | `pdl.rs:51` |
| `permits_verify`: `Verify`, `All` or `Auto` with an eligible entry | `pdl.rs:59` |
| `verify_applies(device, launch_ex, ptx)`: `Auto` needs all three; `Verify`/`All` true (already enforced); `Off`/`Draft` false | `pdl.rs:65` |
| `device_supports`: cc >= 9.0 and driver >= 12030 | `pdl.rs:75` |
| `report(verify_applied)`: `selected` = `auto/off/draft/verify/all`, `default: "auto"`, `verify_scope_applied`, `draft_scope_applied` | `pdl.rs:87` |
| `validate_ptx`: explicit modes strict (draft list for draft/verify/all, verify list for verify/all); `Auto` never fails | `pdl.rs:193` |
| `verify_ptx_ready`: every verify entry present has wait and trigger (Auto's PTX predicate) | `pdl.rs:203` |
| `load_launch`: `off` skips `cuLaunchKernelEx`, `auto` treats it as optional, explicit modes require it | `cuda/driver_pdl.rs:95`, used at `cuda/driver.rs:177` |
| `module_verify`: device check (strict for explicit modes), `validate_ptx`, then `verify_applies` | `cuda/driver_pdl.rs:108`, used at `cuda/driver.rs:649` |
| `Module::pdl_verify` field; `Function::pdl_verify` = module applied AND name in `VERIFY_ENTRIES` | `cuda/driver.rs:738`; accessor `pdl_verify_applied` at `cuda/driver.rs:709` |
| Launch predicate (unchanged): `pdl_verify` scope AND `mode.permits_verify(function.pdl_verify)` | `cuda/driver_graph.rs:705` |
| Draft graph check: `Off` and `Auto` skip the forced off-vs-draft comparison, which needs strict draft PTX | `cuda/native_draft_graph/check.rs:64` |
| Report wiring | `cuda/stream_forward/execution_report.rs:70` |

Behavior by selector:

- Unset (`auto`): on cc >= 9.0, driver >= 12.3, with `cuLaunchKernelEx` resolved and all 40 verify
  entries instrumented in the loaded PTX, every verify-forward launch of a verify entry (eager and
  verify-graph capture) gets `PROGRAMMATIC_STREAM_SERIALIZATION`. If any condition fails,
  ordinary launches are used and there is no error. The report then shows
  `verify_scope_applied: false`. Draft, decode, prefill and teacher launches never get the
  attribute.
- `verify`, `draft`, `all`: strict exactly as before. An ineligible device or driver, a missing
  `cuLaunchKernelEx`, or stale PTX fails at module load.
- `off`: the control. `cuLaunchKernelEx` is not resolved and no entry is ever marked.

Host tests (`kernels::pdl`, 7 total; 2 new, 4 updated):
- `selector_defaults_auto_and_rejects_misspellings`: unset gives `Auto`; `auto`/`AUTO` are rejected.
- `non_unicode_is_not_an_unset_selector`: new.
- `auto_selects_verify_only_where_valid_and_never_draft`: new, covers the Auto predicate and
  `device_supports`.
- `launch_policy_never_enables_an_unqualified_entry`: now includes `Auto`.
- `stale_kernel_is_rejected_even_with_an_instrumented_neighbor`: adds Auto cases (load OK,
  `verify_ptx_ready` false).

KNOWLEDGE:
- `asm-inventory.md`: the verify section title and intro now describe the auto default; the
  draft section title now says opt-in and rejected as default.
- `findings/pdl-verify-20261030.md`: a status block at the top with the 7-pair table.
- `README.md`: a new row for verify PDL.

## Gate results (Carrack, nightly-2026-09-25, CUDA 13.4, `/tmp/mesh-specialize-build.lock` held)

The script is `.omo/notes/pdlv-auto-gates.sh` (run copy at `RT/tmp/pdlv-auto-gates.sh`). Its
bundle recipe is copied from `RT/inputs/build-bundle.sh` (release xtask, sm_120a nvptx with
`-Zbuild-std=core`, the same `.maxnreg` perl rewrite, 3 caps); the shared script was not
modified. Target dir: `RT/tmp/target-pdlv-auto`. Logs: `.omo/notes/pdlv-auto-gate-logs/`
(summary `pdlv-auto-gates.out`, final line `PDLV_AUTO_GATES_PASS`, `EXIT=0`).

| Gate | Result |
| --- | --- |
| `just with-lld cargo fmt --all --check` | PASS |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1861 passed, 0 failed, 1 ignored (7 `kernels::pdl` tests) |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (0 errors) |
| `just with-lld cargo build --release -p xtask` | PASS |
| nvptx PTX (sm_120a, build-std core, 3 `.maxnreg` caps) | PASS |
| `ptxas -arch=sm_120a -v --warn-on-spills` | PASS |
| ptxas resources vs unpatched `a8f0018ee2` (`resource-compare.py`) | PASS: 306/306 entries, no new or larger stack/spill. Register changes are the same five as in pdlv: `attention_kv_append_fp8_hadamard` 22->21, `attention_qk_prepare` 30->34, `_position` 34->38, `fp8_a16_simt_r2v16s_t2` 45->46, `fp8_embedding_gather` 18->17 |
| PTX order (`pdl-order.py`) | PASS: `PDL_ORDER_PASS`, 40 verify + 25 draft entries |
| VERIFY_ENTRIES wait-first/trigger-last check | PASS: `VERIFY_FIRST_LAST entries=40 bad=[]` |
| Bundle `SHA256SUMS` (`sha256sum -c`) | PASS: xtask, probes.ptx, probes.cubin, SOURCE_REVISION all OK |

The first run of the wait-first/trigger-last check failed on 7 attention entries. That was a
checker defect: it treated PTX text order as execution order. LLVM lays out the shared
`trigger; ret` exit block early and branches back to it (`fp8_kv_verify_v2_merge`: the trigger is
at body line 351 of 384, followed by `$L__BB154_28: ret;`, with the loop blocks after it in the
text). The check now uses pdl-order.py's semantics: the wait is the first global or dependency
op, and every trigger falls through to `ret` with no global op or branch. Rerun: PASS. Earlier
attempts also caught a rustfmt diff and a clippy `doc_lazy_continuation` (a doc line starting
with `>= 12.3`). Both were fixed in the source, and the final run is clean from scratch.

Bundle `RT/helper-pdlv-auto-gates`:

```
b22f1b1ebc20cdab1e291871807cc6a1f8386bd3a7b117f46d85e133f68d1b9b  xtask
c9909915eac627ca2026e47fb765d096d8f007214c5030ad51b4501218ad0e7d  probes.ptx
17dd952a08ef6a9f79231303519d2343951387bf812c718fee1687eddc292de8  probes.cubin
cb62f20675a8b0d752deefef3fc4876c4ceb2ff23ce957a968756a4a204ded3b  SOURCE_REVISION
```

`SOURCE_REVISION` = `a8f0018ee25074905a281e7deaed0c4c42a927ab` plus the patch sha256 `5ee24904...93aba8`.

## GPU evidence (parent-run, explicit `verify` vs `off`, bundle e8d8d08e57 + pdlv)

`/data/parity4-evidence-20261025/pdlv2-20261031`, MTP4 pg19-8k, 256 outputs, 7 alternating pairs
per KV, graphs auto. I recomputed these from the per-pair `*-summary.json` and `*-identity.json`
files:

| KV | Wall ms/round off -> verify (median) | Paired ratio median (range) | IDs, rounds, acceptance |
| --- | --- | --- | --- |
| BF16 | 17.017 -> 16.971 | 0.9973 (0.9964-0.9975) | identical 7/7 |
| FP8 | 16.801 -> 16.752 | 0.9972 (0.9704-0.9975); 0.9704 is pair 0, the other six are 0.9972-0.9975 | identical 7/7 |

That bundle used explicit `verify`. The auto bundle launches exactly the same entries under the
same guard whenever `verify_scope_applied` is true. Only the selection and validation code
changed.

## Parent run: sanitizers under the default

`RT/inputs/pdlvsan-auto-run.sh` (local copy `.omo/notes/pdlvsan-auto-run.sh`) is a copy of
`pdlvsan-run.sh` with three changes:
- `BUNDLE` defaults to `RT/helper-pdlv-auto-gates`.
- `MESH_SPECIALIZE_PDL` is unset (auto) instead of `verify`.
- Every case FAILs unless some `pdl` report object in the case JSON has `selected == "auto"` and
  `verify_scope_applied == true` (the boundary check embeds `stream.report()` as `execution`,
  `prefill_boundary_check/mod.rs:100`).

Summary lines are `PDLVSAN_AUTO ...` and the verdicts are `PDLV_AUTO_SAN_PASS|FAIL`. The script
passes `bash -n` and shellcheck. The shared `pdlvsan-run.sh` is unchanged (md5 `fe24872e...`).
Not run by this helper (GPU).

## Proposed commit

```
perf(mesh-specialize): default target verify launches to programmatic dependencies

Unset MESH_SPECIALIZE_PDL now selects auto: verify-forward launches of the
40 audited verify entries (eager and verify-graph capture) carry
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION where compute
capability >= 9.0, the driver is >= 12.3, cuLaunchKernelEx resolves and
every verify entry in the loaded PTX has griddepcontrol.wait first and
launch_dependents last. Otherwise launches stay ordinary without error.
Auto never enables the draft chain, which was rejected as a default.
Explicit verify, draft and all stay strict; off is the control. The
execution report shows the selection and whether the verify scope was
applied.

Each verify entry waits before any global access and triggers after its
last store, so memory seen by every kernel is unchanged: EXACT.

MTP4 pg19-8k, 256 outputs, 7 alternating pairs per KV, verify vs off:
- BF16 KV: wall 17.017 -> 16.971 ms/round, paired median 0.9973
  (0.9964-0.9975), IDs and rounds identical 7/7.
- FP8 KV: wall 16.801 -> 16.752 ms/round, paired median 0.9972
  (0.9704-0.9975; pair 0 is 0.9704, the other six 0.9972-0.9975), IDs
  and rounds identical 7/7.
- Sanitizers (synccheck, filtered racecheck, BF16/FP8, graph auto/off,
  default selector): <PENDING: pdlvsan-auto-run.sh>

Evidence: /data/parity4-evidence-20261025/pdlv2-20261031
```

Before committing, fill in the sanitizer line from `pdlvsan-auto-run.sh`. If it fails, do not
commit the default. Untracked files to add: `src/kernels/pdl.rs`, `cuda/driver_pdl.rs`,
`cuda/driver_tests.rs`, `cuda/native_draft_graph/check/pdl.rs`, `kernels/nvptx/grid_dependency.rs`,
`KNOWLEDGE/findings/pdl-verify-20261030.md`.
