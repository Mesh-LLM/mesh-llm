# Dead code and scratch audit (report only), 2026-10-30

Audit only. Nothing was deleted, moved, staged or committed. The only file written is this report.

- Local repo: `/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime`. The brief named HEAD 6aec9da837, but the parent committed during the audit; HEAD is now **60197e8029** (ddf91df6d5 fquant default, 040104b47b FP8 verify V vector default, 60197e8029 adapter capacity). Every grep below was run against the working tree, untracked files included (`git grep --untracked`).
- Carrack `RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`. Read-only commands only: no cargo, no GPU, no locks taken.
- Active units at audit time (`systemctl --user list-units --all 'parity-*'`): `parity-fiverow.service` was active (uses `RT/helper-fiverow-gates`). `parity-san2.service` was active and then went inactive; `tmp/san2.out` ends `SAN2_DONE`. san2 used `helper-fquant-gates` and `helper-fp8vattn-gates`. There are no timers.
- Method for host references: every `.visible .entry` name in the PTX of five recent bundles (314 names: mtpops3, fp8ml, fiverow, fp8vattn, gdn) was checked against `"<name>"` string literals in `crates/mesh-specialize/{src,reference,validation}` and `tools/xtask`. Names built by `format!` were then checked by hand (`nvfp4_swiglu_tma.rs:309-338` builds the `_ws`, `_ldm`, `_ldm_split` and `tma128_ldm` names; `canonical_nvfp4_rows.rs:158,192` builds the `_t{tokens}` names). A Python walk over `mod`/`#[path]`/`include!` from `src/lib.rs`, `validation/main.rs`, `kernels/nvptx/probes.rs` and `tools/xtask/src/main.rs` found the files the compiler never sees.

## Kernel resolution result (`kernels/nvptx`)

Every compiled entry is resolved by host code, either by literal name or by the `format!` patterns above, except these three:

| Entry | Source | Host resolution |
| --- | --- | --- |
| `nvfp4_a4_linear_add_prefill_t96` | `nvfp4_a4_small.rs:245` | none |
| `nvfp4_a4_swiglu_prefill_t96` | `nvfp4_a4_small.rs:353` | none |
| `nvfp4_decode` | `nvfp4_decode.rs:31` | none. The only `"nvfp4_decode"` literal is a JSON report key in the uncompiled `resident_native_mtp_bench.rs:166` |

Five more entries in the source tree are never compiled, because their modules are not declared in `probes.rs`: `fp8_mlp_verify_fused`, `nvfp4_a4_linear_add_prefill_tma128_ldm_pair_columns`, `nvfp4_a4_swiglu_prefill_tma_ldm_pair_columns` and `nvfp4_prefill_large`. (`prefill_fused_quant` showed up as missing only because the reference bundles predate ddf91df6d5; it is now live.)

`fp8_a16_small_t_w4v16_segments` appears only in the fiverow bundle. It is not in the tree and is in flight, so it is out of scope.

## (A) Code to remove

All are reversible through git history. KNOWLEDGE findings are kept; each removal commit appends a "source removed in <sha>" line to the owning finding instead of deleting it.

| # | Path / symbol | What it is | Proof (command → result) | Coupled edits | Risk |
| --- | --- | --- | --- | --- | --- |
| A1 | `src/kernels/cuda/candidate_attention_trial.rs` + `candidate_attention_trial/*` (7 files) | Unregistered 2026-10-13 private attention trial ("source handoff only", `findings/candidate-attention-operator-first-batch.md`) | Reachability walk: UNREACHED. `git grep -n -w candidate_attention_trial -- crates tools ':!**/*.sha256' ':!**/excluded-originals.json' \| grep -v KNOWLEDGE/findings` → (empty) | Finding: append a removal note | Low. Not compiled |
| A2 | `src/kernels/cuda/candidate_q8_prefill_trial.rs` + `candidate_q8_prefill_trial/*` (7 files) | Unregistered Q8 prefill trial ("source handoff only") | UNREACHED. Same grep with `-w candidate_q8_prefill_trial` → (empty) | `findings/candidate-q8-prefill-operator-first-batch.md` note | Low |
| A3 | `src/kernels/cuda/resident_native_mtp_bench.rs` + `/{accounting,evidence,execution}.rs` | Unregistered MTP bench (680b91ab6a) | UNREACHED. `-w resident_native_mtp_bench` → (empty) | none | Low |
| A4 | `src/kernels/cuda/resident_native_mtp_norm_trial.rs` + `/{comparison,fixtures,tests}.rs` | Unregistered norm trial | UNREACHED. `-w resident_native_mtp_norm_trial` → (empty) | none | Low |
| A5 | `src/kernels/cuda/resident_native_speculation_trial.rs` + `/{execute,fixture,oracle,report,tests}.rs` | Unregistered speculation trial | UNREACHED. `-w resident_native_speculation_trial` → (empty) | none | Low |
| A6 | `src/kernels/mtp_norm_schedule.rs` + `/{admission,tests}.rs` (`MESH_SPECIALIZE_MTP_NORM_KERNEL`) | Unregistered MTP norm selector ("Not registered, compiled or executed", `findings/mtp-norm-selector-first-batch.md`). MTP draft norms are now covered by the committed wide-norm default (6aec9da837) | UNREACHED. `-w mtp_norm_schedule` → (empty). The env var appears in no evidence script | Finding note | Low |
| A7 | `src/kernels/cuda/resident_norm/queued_rows.rs`, `resident_norm/row_input.rs` | Unregistered borrowed-norm-rows sources. Keep `queued_rows/completion*`: `lib.rs:177` compiles it as a standalone test module | UNREACHED. `git grep -n -E 'mod (queued_rows\|row_input)\b\|queued_rows\.rs"\|row_input\.rs"' -- crates/mesh-specialize/src` → (empty) | `findings/borrowed-norm-rows-first-batch.md` note | Low. Keep `queued_rows/completion/` |
| A8 | `kernels/nvptx/nvfp4_a4_{linear_add,swiglu}_pair_columns.rs` + `/{consumer,pipeline}.rs`; `reference/nvfp4_a4_{linear_add,swiglu}_pair_columns.rs` + subfiles (1441 lines) | Unregistered pair-column candidates ("unregistered and unqualified") | nvptx and reference walks: UNREACHED. `git grep -n -E 'mod <name>\b\|<name>\.rs"\|<name>::' -- crates/mesh-specialize tools` → only `excluded-originals.json` (evidence path list) | `findings/a4-*-pair-columns-first-batch.md` notes. No asm-inventory rows | Low |
| A9 | `kernels/nvptx/fp8_mlp_verify_fused.rs` + `/arithmetic.rs`; `reference/fp8_mlp_verify_fused.rs` + `/{projection,tests}.rs` (540 lines) | Item 16 fused verify MLP, DEFERRED (`findings/mtp-graph-and-fused-mlp-deferral-20261015.md:11-15`: "unregistered … no flag or callers … tests are uncompiled") | UNREACHED. The grep matches only `excluded-originals.json` and the finding's own code sample | Finding notes | Low |
| A10 | `nvfp4_a4_small.rs`: entries `nvfp4_a4_{linear_add,swiglu}_prefill_t96`, `SHARED_BYTES_T96` and its const asserts (lines 27-35, 237-253, 345-361) | M96 tile, rejected 2026-10-10 (-5.7%, "not routed"; `findings/stream-prefill-a4-small-tiles-20261010.md:16,22`) | `git grep -n -E '"nvfp4_a4_(linear_add\|swiglu)_prefill_t96"\|_t96\b' -- crates/mesh-specialize/src tools/xtask crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025 \| grep -v fp8_a8_prefill_tma_t96` → (empty). Only historic `ptxas.txt` logs name it | Finding line 22 ("stays in the PTX"): append a removal note. asm-inventory has no t96 row | Low. The PTX diff must show only the 2 entries removed |
| A11 | `kernels/nvptx/nvfp4_decode.rs` (entry `nvfp4_decode`) + `mod nvfp4_decode;` at `probes.rs:185` | Dedicated transposed NVFP4 decode. Gain under 1%; the grouped-dot exact decode was chosen instead (asm-inventory "Dedicated NVFP4 decode") | `git grep -n -P '"nvfp4_decode"' -- crates/mesh-specialize/src tools/xtask crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025` → only the JSON key in the uncompiled A3 file. `grep -rn 'nvfp4_decode::' kernels/nvptx` → (empty). `KNOWLEDGE/evidence/decode-gap-ninfer-20261016/p5-decode-gap-a.sh:106` is a substring classifier and still works | asm-inventory.md:502-507: mark as removed (keep the paragraph). `probes.rs` already has an uncommitted hunk (`+mod gdn_verify_prepare`), so commit only this one line | Low-medium. Do after A3 |
| A12 | `MESH_SPECIALIZE_FP8_ATTN_W4` selector: `src/kernels/cuda/stream_forward/verify_schedule/attention_w4.rs` (166 lines), `mod attention_w4` + field/ctor/report key (`verify_schedule.rs:16,312,353,396`), call at `attention_projections.rs:15`; kernel `kernels/nvptx/a16_verify/gap_attention.rs` (`fp8_gap_attn_t5_w4s1`) + `mod gap_attention` (`a16_verify.rs:26`) | Opt-in W4 attention input. REJECTED by request A/B (notepad 21:01: BF16 0.9997, FP8 1.0019 slower). Evidence `/data/parity4-evidence-20261025/w4attn-request-ab-20261029-d91jLj` | `git grep -n -E 'FP8_ATTN_W4\|fp8_gap_attn\|attention_w4' -- crates/mesh-specialize/KNOWLEDGE/evidence tools/xtask/src/specialize/parity_contract scripts just` → (empty). Not in `exact-control-env.json` (its 72-key env list checked) or any run script | asm-inventory.md:19 row: mark as removed. `findings/fp8-attention-w4-20261029.md`: add a REJECTED + removed note. Execution reports lose `verify_schedule.attention_w4` (no collector reads it) | Medium. Touches the verify dispatch path. Needs host tests + BF16/FP8 MTP4 ID identity vs HEAD |

Before deleting each file group, re-check that its grep is still empty. The file lists above came from `python3 /tmp/dca/reach.py` (the reachability script described at the top). The file is in `/tmp` on the Mac; rerun it from `crates/mesh-specialize`.

## (B) Scratch to remove

The candidates that own these dirs are already decided (committed or rejected). Each was checked against the two parity units and the queued scripts (`fiverow-run.sh`, `san2.sh`), and none is cited by KNOWLEDGE (`git grep` for the dir names).

### Local `.omo/notes` (gitignored by `.gitignore:15 .omo/*`)

| Path | Size | Reason | Owner (decision) |
| --- | --- | --- | --- |
| `w4attn-base/`, `w4attn-src/` | 519M + 583M | Source tree copies | W4 (rejected, 21:01) |
| `vattn-base/`, `vattn-source/` | 520M + 585M | Tree copies | vattn (committed 88e269f4eb) |
| `identity-work/` | 584M | Tree copy | identity manifest (committed a5e57a21db) |
| `fquant-base/`, `fquant-tree/` | 585M + 585M | Tree copies (cited only by superseded `fquant-checkpoint.md`) | fquant (committed ddf91df6d5) |
| `mtpops-base/`, `mtpops-work/` | 585M + 585M | Tree copies | mtpops (committed 6aec9da837) |
| `kernel-gap-tree/` | 534M | Tree copy | kernel-gap / W4 (rejected) |

Subtotal: about 5.6 GB. Small helper reports, patches and gate logs (well under 100 MB in total) are not proposed. They are the parent's working record.

### Carrack RT top-level (sizes from `du -sh`)

| Path | Size | Owner (decision) |
| --- | --- | --- |
| `helper-vattn`, `helper-vattn-gates`, `helper-vattn-build.sh`, `vattn-run.sh`, `vattn.md`, `vattn.patch` | 659M+44M+small | vattn committed |
| `helper-vattnfix`, `helper-vattnfix-gates`, `helper-vattnfix-build.{sh,out}`, `vattnfix-run.sh` | 660M+44M | vattn fix committed 88e269f4eb |
| `helper-mtpfc`, `helper-mtpfc-gates` | 660M+44M | MTP FC committed 2094d80696 |
| `helper-mtpdec-gates`, `helper-mtpdec-{gates,attribution}.sh` | 44M | mtpdec rejected (00:25) |
| `helper-gdn` | 586M | GDN prepare rejected (08:30). Keep `helper-gdn-gates` (see C) |
| `helper-mtpops-gates`, `helper-mtpops2`, `helper-mtpops2-gates`, `helper-mtpops3`, `helper-mtpops3-gates` | 156M+660M+45M+660M+45M | mtpops committed 6aec9da837. Keep `helper-mtpops` (see C) |
| `helper-combined`, `helper-combined-gates` | 660M+35M | Stacked bundle. All its candidates are now decided |
| `helper-fp8ml`, `helper-fp8ml-headclean`, `helper-fp8ml-iter` | 586M+586M+26M | fp8ml committed 4695d9d591. Keep `-gates`/`-analysis` (see C) |
| `helper-fquant-prev-1793341429`, `helper-fquant-gates-prev-1793341486`, `helper-fquant-candidate.patch`, `helper-fquant-gates.sh` | 586M+64K+small | Superseded fquant attempt (committed ddf91df6d5) |
| `helper-fp8vattn`, `helper-fp8vattn-gates` | 586M+91M | Committed 040104b47b. san2 (the last user) finished `SAN2_DONE` |
| `helper-readchain`, `-gates`, `-head`, `-head-bundle`, `helper-readchain-{gates.out,gates.sh,run.sh,patch}` | 586M+35M+586M+35M | Committed e7f863fe14 |
| `helper-autofix-gates` | 34M | Committed 17d4fcc102 |
| `helper-reattr-gates`, `helper-reattr-{build.out,build.sh,run.sh,py}` | 35M | Reattribution done (09:35). The script copy lives in `.omo/notes/reattr.py` |
| `simt1-tree`, `simt1-src`, `simt1-control-src`, `simt1-bundle`, `simt1-control-bundle`, `simt1-gates` | 598M+17M+17M+34M+16M+104K | simt1 rejected (`/data/.../nvfp4-down-simt1-operator`) |
| `head-tree-a5e57a21db`, `head-tree-fb5ae9ecbc` | 659M+658M | Trees only. Keep the `head-bundle-*` dirs (KNOWLEDGE cites them) |
| `restore-cand-tree` | 659M | Restore zero-skip committed 89fa214434. Keep `restore-cand-bundle` (cited) |
| `peakmem-gate` | 584M | peakmem import committed 82a63baadc |
| `helper-fiverow-gates.sh` (top-level copy) | 4K | Stray. The unit runs `inputs/fiverow-run.sh` |

RT top-level subtotal: **13 GB** (measured `du -sch` over exactly this list). Excluded on purpose: `helper-pdl*`, `helper-pdlv-gates` (PDL in flight); `helper-splitk*` (split-K in flight); `helper-fiverow*` (unit active); `helper-adapter-cap` (its SHA256SUMS feed the pending manifest regen).

### Carrack `RT/tmp` target dirs and tarballs

| Path | Owner (decision) |
| --- | --- |
| `target-vattn` (3.3G), `target-vattnfix` (1.7G) | vattn committed |
| `target-mtpfc` (3.4G) | MTP FC committed |
| `target-mtpdec-nvptx` (75M) | mtpdec rejected |
| `target-gdn` (1.9G), `target-gdn-ptx` (74M) | GDN prepare rejected |
| `target-mtpops` (1.9G), `target-mtpops2` (1.7G), `target-mtpops3` (1.7G) | mtpops committed |
| `target-combined` (1.7G) | Stacked bundle, decided |
| `target-fp8ml` (1.8G), `fp8ml-head.tar.gz` (99M) | fp8ml committed |
| `target-fquant` (1.8G) | fquant committed |
| `target-fp8vattn` (1.9G) | Committed |
| `target-readchain` (1.8G), `rebundle-e7f863fe14.tar.gz` (99M) | readchain / rebundle committed |
| `target-adapter-cap` (2.1G) | Adapter capacity committed 60197e8029. Build output only |
| `target-headbundle` (288M) | Old head bundle (10-29 12:22) |
| `target-w4attn-ptx` (74M) | W4 rejected |
| `simt1-nvptx` (74M), `simt1-control-nvptx` (74M) | simt1 rejected |

RT/tmp subtotal: **27 GB** (measured `du -sch`). Excluded: `target-pdl`, `target-splitk*`, `splitk-*` (in flight); `target-fiverow`, `fiverow-head.tar.gz` (unit active); `target`, `target-zerogate`, `cache` (see C); and the many small `*.out` logs.

### `/tmp/z*` scratch

| Host | Path | Size | Reason |
| --- | --- | --- | --- |
| Mac | `/tmp/zz.go` | 0B | Empty stray file (10-30 14:40) |
| Carrack | `/tmp/zfix-build.log`, `/tmp/zfmt.log` | 5K, 0.5K | Gate logs for 17d4fcc102 / e7f863fe14 (committed) |
| Carrack | `/tmp/zg-{fmt,clippy,test}.log`, `/tmp/zx-{fmt,clippy,test}.log` | ~245K | Gate logs for 15:57-16:04 commits (all committed by 16:04) |

The local `/tmp/zint*`, `/tmp/zprom`, `/tmp/zfix`, `/tmp/zfp8ml` worktrees no longer exist.

## (C) Borderline: needs a decision or more proof

| Item | Why it is not in A/B | Missing proof / decision |
| --- | --- | --- |
| `src/checkpoint/ninfer_bundle.rs` + `_tests.rs`, `tools/xtask/src/specialize/ninfer_bundle.rs` (1317 lines, uncompiled) | `PLAN.md:632-633` says "Paused: offline `ninfer_bundle` (preserved, not deployed)" | User decision to un-preserve. Then update PLAN.md and `optimizations/ninfer-artifact-import.md` |
| `kernels/nvptx/nvfp4_prefill_large.rs` (408 lines, uncompiled) | `PLAN.md:633` lists it as paused, "unqualified" | Same: un-preserve decision |
| simt1 check: `SIMT1_DOWN`, `check_down_simt1`, `run_down_simt1`, xtask subcommand `nvfp4-down-simt1-check` (`specialize.rs:159`), `entry!(nvfp4_down_simt1_t2..t5)` (`nvfp4_down_shared_tokens.rs:511-514`) | Rejected (`/data/.../nvfp4-down-simt1-operator/score.json`). But it is reachable from an xtask subcommand, and `technique-matrix.md:160` (LIVE) still says it is "queued" | First update technique-matrix line 160 to "rejected". Then it becomes A (one commit: subcommand + host + 4 entries + asm rows if any) |
| GDN verify prepare (`MESH_SPECIALIZE_GDN_VERIFY_PREPARE`, `gdn_verify_prepare.rs`, `PREPARE_KERNEL`) | Rejected (08:30, `/data/.../gdn-20261030`). But the code exists only as uncommitted working-tree hunks/untracked files (gdn_verify_v2*, stream_forward.rs, probes.rs, asm-inventory), which the brief marks LIVE | Parent decides: commit the negative finding only and drop the hunks, or keep them as an opt-in |
| Old negative opt-in selectors: `NVFP4_TMA_WS` (+`_ws` entries), `FP8_PREFILL_TMA_TILE`, `FP8_PREFILL_STAGES`, `FP8_PREFILL_SPLITK`, `FP8_PREFILL_TRIPLE` | Negative per README, but each is driven by its own KNOWLEDGE evidence script (`stream-prefill-tma-ws-20261010/p1run.sh`, `p6run.sh`, `w25.sh`/`w57.sh`, `p7run.sh`, `w58.sh`/`w59.sh`). The rule says that makes them LIVE | Policy decision: may evidence scripts for negative results go stale? `FUSED_NORM_FP8` and `DECODE_CODEGEN` are in `exact-control-env.json` and stay LIVE |
| RT `helper-mtpops`, `helper-gdn-gates`, `helper-fquant`, `helper-fquant-gates`, `helper-fp8ml-gates`, `helper-fp8ml-analysis`, `head-bundle-*`, `restore-cand-bundle` | Cited by committed findings (`mtp-operators-20261030.md:165`, `gdn-verify-prepare-20261030.md:122`, `prefill-fused-quant-20261030.md:59`, `fp8-prefill-mainloop-20261030.md:33,83`, parity4 md files) | Copy the cited files to /data evidence (or accept dangling citations) before removal |
| `helper-adapter-cap-src` (586M) | The notepad TODO regenerates manifest hashes from `RT/helper-adapter-cap/SHA256SUMS` | Confirm the regen needs only the bundle, not the src tree |
| RT 2026-10-25 outputs: `head-long` (33G, a single `case-0000-bytes`), `verify-full-state` 16G, `verify-fold-state` 9.4G, `head-edges` 9.3G, `head-safety` 5.4G, `head-eos` 4.5G, `default-proof` 4.1G, `smoke` 3.2G, `failure-smoke` 1.9G, verify-* and head-divergence* (58G with the other verify/head-divergence dirs) | Evidence-shaped outputs. Several are cited by KNOWLEDGE run scripts (`run-head-long.sh` writes `$ROOT/head-long`, etc.). AGENTS.md says never delete failed evidence | Confirm a summary/checksum copy exists under KNOWLEDGE or /data, then slim (keep json/log, drop `*-bytes`), as was done for /data on 10-30 |
| RT `tmp/target` (5.6G, 10-25), `zero-gate` (2.5G, modified 16:03 today), `tmp/target-zerogate` (1.4G), `tmp/cache` (1.1G) | `zero-gate` and its target were touched during this audit (the parent's active gate tree). `tmp/target` is the base target for `RT/src` scripts | Ask the parent |
| Mac `/tmp/zg.tar` (529M), `/tmp/zg-ov.tar` (44K), written 16:03 today | Transfer of the tree and overlay for the 60197e8029 gates. Probably done, but very recent | Parent confirms |
| Repo-root untracked `KNOWLEDGE/` (8K, a stray, different copy of `boundary-batch-loader-20261026.md`) | Notepad: "left alone" | User decision |
| `.omo/notes/kernel-gap-build` (24M), `peakmem-work`, `kernel-gap-ninfer`, `mtpops-ninfer` (small) | Cited by the helper reports `kernel-gap-report.md` and `peakmem-import.md` | Low value; decide with the reports |

## Totals

- Code (A): 12 items, about 5.0k lines of uncompiled source (A1-A9: 955 + 1526 + 598 + 166 + 1441 + 540 lines) plus 3 compiled PTX entries (2× t96, `nvfp4_decode`) and 1 rejected selector with its kernel (A12: 166 + 239 lines plus call sites).
- Scratch (B): about **45.6 GB**. Local 5.6 GB, Carrack RT 13 GB, RT/tmp 27 GB, /tmp under 1 MB.
- Borderline (C): about 100+ GB more on Carrack, mostly 10-25 state-byte outputs. Each needs the decision listed above.

## Ordered removal plan (atomic Conventional Commits)

Each code commit is built in an isolated tree (HEAD + that change) on Carrack under `flock /tmp/mesh-specialize-build.lock`, with fmt, tests, clippy, xtask clippy and the PTX build. For PTX commits, the `.visible .entry` diff against HEAD must show only the named entries removed. Use path-limited `git add` so the uncommitted gdn/kv/stream_forward/probes/asm-inventory hunks stay out.

1. `refactor(mesh-specialize): drop unregistered host trial sources`: A1-A7 (no compiler change expected; tests and clippy must be unchanged). kb: append removal notes to the 4 cited findings.
2. `refactor(mesh-specialize): drop unregistered device candidate sources`: A8, A9 (nvptx + reference). PTX must be byte-identical. kb: notes in the pair-columns and fused-MLP findings.
3. `refactor(mesh-specialize): remove unrouted M96 NVFP4 A4 prefill entries`: A10. PTX: only the 2 t96 entries gone. kb: note in `stream-prefill-a4-small-tiles-20261010.md`.
4. `refactor(mesh-specialize): remove the dedicated NVFP4 decode entry`: A11 (after 1). PTX: only `nvfp4_decode` gone. Commit only the `probes.rs` line, not the pending `gdn_verify_prepare` hunk. asm-inventory: mark the section removed.
5. `refactor(mesh-specialize): remove rejected FP8 W4 attention-input selector`: A12. PTX: only `fp8_gap_attn_t5_w4s1` gone. asm-inventory row 19 and the finding updated. GPU proof (parent-queued): BF16 and FP8 MTP4 pg19-8k IDs identical to HEAD.
6. (After the C decisions) `refactor(mesh-specialize): remove the rejected simt1 down check` with a technique-matrix line 160 update.
7. Scratch (no commit): delete the B lists, then local `.omo/notes` trees. Write a receipt like `RT/tmp/cleanup-receipt-20261030.txt`, but first re-check `systemctl --user list-units 'parity-*'` and `grep -l <dir> RT/inputs/*.sh` for any newly queued script.

## manualQa

surfaceEvidence (CLI/data-shaped; all commands were run in this session):

| Scenario | Criterion | Surface | Invocation | Verdict | Artifacts |
| --- | --- | --- | --- | --- | --- |
| S1 | Kernel name resolution | Local git + Carrack PTX | `grep -oE '^\.visible \.entry …' $b/probes.ptx` for 5 bundles; per-name `git grep --untracked "\"$e\""` | PASS | `/tmp/dca/all.entries`, `/tmp/dca/nolit.txt` |
| S2 | Uncompiled sources | Python mod walk | `python3 /tmp/dca/reach.py` (crate) + nvptx/xtask variants | PASS | `/tmp/dca/unreached.txt` |
| S3 | Empty-grep proofs | git grep | commands in table A | PASS | `/tmp/dca/proofs.txt` |
| S4 | Live units / queued scripts | Carrack systemd | `systemctl --user list-units --all 'parity-*'`; `grep -oE … inputs/{fiverow-run,san2}.sh` | PASS | quoted above |
| S5 | Scratch sizes | du | `du -sh`/`du -sch` per list | PASS | `/tmp/dca/rt-top.txt` |
| S6 | KNOWLEDGE citations of RT dirs | git grep | `git grep -h -o -E '(parity4-20261025\|\$RT\|\$ROOT)/…'` intersected with RT dir names | PASS | `/tmp/dca/kref.txt`, `/tmp/dca/rt-kref-hit.txt` |

adversarialCases:

| Scenario | Criterion | Class | Expected | Verdict |
| --- | --- | --- | --- | --- |
| X1 | Kernel names built at runtime | Dynamic `format!` names | `_ws`/`_ldm`/`_ldm_split`/`tma128_ldm`/`_t{n}` treated as LIVE | PASS (`nvfp4_swiglu_tma.rs:309-338`) |
| X2 | Files reached through `#[path]` from elsewhere | Hidden module edge | `queued_rows/completion.rs` kept LIVE (`lib.rs:177`) | PASS |
| X3 | Repo changed during the audit | Concurrent mutation | HEAD moved 6aec9da837 → 60197e8029; findings re-checked on 60197e8029 | PASS |
| X4 | A unit started after the audit | Race with the GPU queue | The plan re-checks units and scripts before deleting scratch | PASS |
| X5 | Evidence deletion | Never delete failed evidence | KNOWLEDGE and /data are untouched; RT state-byte outputs moved to C | PASS |
