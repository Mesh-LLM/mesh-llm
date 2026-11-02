# MTP draft attention: promote to `auto` default (helper st_01a18fc6, 2026-10-31)

Base: local HEAD `a8f0018ee25074905a281e7deaed0c4c42a927ab`. Work tree: detached local worktree
`/Users/ndizazzo/dev/worktrees/mtpatt-auto` (no commits; the main worktree's index is untouched).
Patch: `.omo/notes/mtpatt-auto.patch` (`git diff a8f0018ee2`, 5 files, +173/-35, includes the KB entry).
Carrack tree: `RT/helper-mtpatt-auto` (git archive a8f0018ee2 + patch). Bundle: `RT/helper-mtpatt-auto-gates`.

## Design

`MESH_SPECIALIZE_MTP_ATTENTION` becomes a tri-state, the same pattern 17d4fcc102 used for verify attention:

| Value | Meaning |
|---|---|
| unset | `auto`: the candidate runs exactly where `on` would be valid; everywhere else the existing path runs silently |
| `on` | strict: an eligible preparation without BF16 V storage still fails with "MTP attention candidate requires BF16 V storage" |
| `off` | control: never selected |

- `kernels/mtp_ops.rs:20-36` defines `Mode {Off, On, Auto}` and `name()`. `:38-47` parses unset as `Auto` and keeps the same strict error text. `:61-64` makes `attention()` return `Mode`. `norms()` (`:56-59`) is `mode != Off`, so its behavior is unchanged (unset still means on).
- `mtp_ops.rs:66-81` adds `attention_selected(mode, eligible, bf16_v)`, the single predicate. `on` has the `ensure!` that used to live at both call sites.
- `mtp_ops.rs:83-102` adds process counters (`record_attention`, `attention_counts`) for a truthful report.
- Eager path `cuda/resident_attention_split.rs:66-90`: `eligible = native_mtp && rows <= 5`. `bf16_v` is the same reader-entry comparison the old `ensure!` used, and it is evaluated only when eligible and the mode is not off. Native MTP preparations are counted.
- Graph path `cuda/native_draft_graph/attention.rs:219-233`: this is reached only for BF16 draft KV (FP8 returned at :219-220). It is native MTP with one row, so `eligible = true`. `bf16_v` is the old position-reader comparison. Each graph build is counted.
- Report `cuda/stream_forward/speculation/bench.rs:129-137`: `execution.stream_forward.mtp_attention.selected` is `auto`/`on`/`off` (was `on`/`off`). New fields are `applied` and `existing` (process BF16 draft attention preparations that took the candidate or the existing path: eager per call, graph per build) and `counts_are`.
- The validation-only call at `cuda/resident_native_mtp_forward.rs:151` still surfaces a bad value at model construction.
- Module doc comment (`mtp_ops.rs:1-7`) is updated. The KB entry is `KNOWLEDGE/evidence/parity4-20261025/mtp-attention-auto-20261031.md`.

Behavior note: the old code consulted the selector before checking eligibility. With `on` and a non-eligible shape (rows > 5, or not native MTP), the old code never errored. That is still true: `on` errors only when eligible and V is not BF16.

## FP8 path unaffected (code reading)

With `MESH_SPECIALIZE_KV_DTYPE=fp8` and `MESH_SPECIALIZE_MTP_DRAFT_FP8_KV` unset:

1. `mtp_draft_fp8_kv.rs:56-62`: `default_on = kv == Fp8 && profile == SplitDecode`. The profile defaults to split-decode (`attention_profile.rs:78`), so `Mode::parse(None, true)` gives `On` (`:35`). `active()` (`:81-90`) is then true, so `state_kv_dtype()` is `Fp8` (`:93-99`).
2. `cuda/resident_mtp.rs:219-226`: `mtp_state_layout` calls `regions(active()=true, ...)`, which includes `mtp.attention.k_scale` (`mtp_draft_fp8_kv.rs:129-140`). The native draft model uses that same layout (`resident_native_mtp_forward.rs:225`).
3. Eager: `resident_attention_core.rs:68-70` returns into `resident_attention_draft_fp8::run` when `selected(state, "mtp")` holds, and `resident_attention_draft_fp8.rs:22-24` is `prefix == "mtp" && K_SCALE present`. That return happens before `resident_attention_split::Prepared::new` (`:84`), the only eager caller of the selector.
4. Graph: `native_draft_graph/attention.rs:219-220` returns `core_fp8` when `K_SCALE` is present, before the selector at `:223`.
5. Target attention (`state_prefix != "mtp"`) passes `native_mtp = false` (`resident_attention_core.rs:89`), so `eligible = false`, and `attention_selected` returns `Ok(false)` in every mode.

So under FP8 target KV with the default draft FP8 KV, Auto (and `on`) never reaches the BF16 check. The FP8 V path cannot trigger the strict error in `auto` anyway: `auto` maps `bf16_v = false` to the existing path.

Host tests (`mtp_ops.rs` tests module):
- `unset_is_auto_explicit_values_parse_and_unknown_values_fail` covers both env names and `Mode::name`.
- `auto_selects_only_where_on_is_valid_and_on_stays_strict` covers the full predicate truth table for Auto, On and Off.
- `fp8_draft_layout_carries_the_scale_region_that_routes_before_the_selector`: the FP8 draft layout has `K_SCALE` and the BF16 layout does not. Both FP8 early returns key on this.

The route through `active()` itself is not unit-tested with FP8 env because the process `OnceLock`s make env-driven tests order-dependent. The GPU script's (b) arm proves it end to end.

## Gates (Carrack, nightly-2026-09-25, own target `RT/tmp/target-mtpatt-auto`, under `/tmp/mesh-specialize-build.lock`)

Script: `.omo/notes/mtpatt-auto-gates.sh` (copied to `RT/tmp/mtpatt-auto-gates.sh`; `RT/inputs/build-bundle.sh` recipe adapted, shared script not modified). Logs: `.omo/notes/mtpatt-auto-gates/`.

| Gate | Result |
|---|---|
| `cargo fmt --all --check` | PASS |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS, 1856 passed, 0 failed, 1 ignored (3 new mtp_ops tests) |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (only workspace manifest warnings, no lints) |
| `just with-lld cargo build --release -p xtask` | PASS |
| nvptx sm_120a PTX (build-bundle.sh recipe) | PASS, 3 `.maxnreg` caps (same count as build-bundle.sh) |

Bundle `RT/helper-mtpatt-auto-gates` (`sha256sum -c SHA256SUMS` OK on Carrack; `mtpatt-auto-gates/bundle-verify.txt`):

```
27e523cb9ce09026080257f98ba549e0ed69b09db1787fe6c25a4255ae08d384  xtask
0f8942d54327916a2e4ccff4f34f429c8b931594b034aa1dc07660c403e46cf2  probes.ptx
c39a0f2fa9ea88ce2e0d6d8585d0882501de985ffa5ed008ea76d088f5f19a9b  SOURCE_REVISION
```

SOURCE_REVISION reads `a8f0018ee25074905a281e7deaed0c4c42a927ab+mtpatt-auto.patch`. The built source diff (`crates/mesh-specialize/src` part of the patch, sha256 b24b8790...a125) is byte-identical to the patch here. The patch also adds only the KB markdown. This change is host-only: no file under `kernels/nvptx` changed.
The run script is staged at `RT/inputs/mtpatt-auto-run.sh` (`bash -n` OK, shellcheck clean locally).

## GPU run (parent only): `.omo/notes/mtpatt-auto-run.sh`

Copy to `RT/inputs/mtpatt-auto-run.sh` and run as in its header (`systemd-run --user -p MemoryMax=48G -p MemorySwapMax=8G`). The script refuses to start without a cgroup memory.max. It takes a blocking `flock 9` on `/tmp/mesh-specialize-gpu0.lock` and writes to an owned new `EVIDENCE_ROOT`.

- (a) Six sanitizer rows, modeled on `RT/inputs/mtpops2-run.sh:45-70`: memcheck, synccheck and racecheck × graphs auto/off, on the BF16 MTP4 2049-token boundary case, with every `MESH_SPECIALIZE_*` unset (selector = auto). racecheck runs with `--kernel-name kns=mtp_ --kernel-name kns=attention_split_fine_bf16_mma --launch-count 200`. Any failure stops the run.
- (b) FP8: `fp8-unset` and `fp8-off` (MTP4 pg19-8k, 256 outputs, draft FP8 KV at its default). Both must complete with rc 0, 256 IDs, and `applied == 0`. Selected must be `auto` and `off` respectively, and the IDs must be identical.
- (c) BF16: `bf16-unset`, `bf16-off`, `bf16-on`. `unset` must report `selected=auto` with `applied > 0` and IDs identical to explicit `on`. `off` must have `applied == 0`. Unset-vs-off ID identity is recorded but not required (CHANGED; the 7 earlier pairs happened to be identical).
- Final line: `MTPATT_AUTO_PASS` or `MTPATT_AUTO_FAIL`. Per-check lines go to `checks.txt` and run summaries to `runs.jsonl`.

## Proposed commit message

```
perf(mesh-specialize): select MTP draft attention MMA by default where BF16 V allows it

MESH_SPECIALIZE_MTP_ATTENTION unset now parses to auto: the BF16 grouped MMA draft
partial and natural merge run exactly where explicit on is valid (native MTP, rows <= 5,
BF16 V storage, BF16 draft KV); every other draft attention keeps the existing path.
Explicit on keeps the strict "requires BF16 V storage" error; off is the control. FP8
draft KV (the default under FP8 target KV) routes to its grouped FP8 path on the
k_scale region before the selector is read, so FP8 runs cannot fail at startup the way
the verify-attention default did before 17d4fcc102. The report records selected
auto/on/off and applied/existing preparation counts.

7 alternating BF16 pairs, MTP4 pg19-8k, 256 outputs: decode 17.014 -> 16.845 ms/round
(paired ratio median 0.9901, range 0.9900-0.9912), draft -0.130 ms/round; generated
IDs, rounds and acceptance identical in all 7 pairs, both arms deterministic.
Arithmetic CHANGED, draft-only (NLL scoring runs only the target).

1856 lib tests, clippy -D warnings, fmt.
```

Before committing, append the GPU proof line from `mtpatt-auto-run.sh` (sanitizers 6/6, FP8 unset == off, BF16 unset applied).
