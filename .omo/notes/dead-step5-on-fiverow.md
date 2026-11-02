# Dead-code step 5 regenerated on the five-row promotion, 2026-10-31

`dead-step5-on-fiverow.patch` replaces `dead-step5.patch` when the five-row promotion
(`tmpfiverow`, 521f9ecbb8 = main 2b1543595a + five-row) lands first. It is a diff
relative to 521f9ecbb8 and was made in the detached worktree `/tmp/zd5b`. Nothing was
committed.

Compared with the old step 5, there are three differences:

- `kernels/nvptx/a16_verify.rs`: the `mod gap_attention;` deletion now sits after
  five-row's `mod fp8_w4v16;`.
- `verify_schedule/attention_w4.rs` is deleted in its five-row form, where `requested`
  is `pub(super)`.
- `verify_schedule/fiverow.rs`: the admission clause
  `|| (attention && verify.attention_w4.requested)` is dropped. The selector defaulted
  to off and is now removed, so this clause was always false on every remaining path.
  Behaviour is preserved.
- kb: `findings/fiverow-projection-20261030.md` gets one sentence saying that the W4
  clause was dropped and the GDN T16 clause stays. The asm-inventory and
  fp8-attention-w4 edits are the old patch's, unchanged.

Stat: 9 files, +14 / -416.

Apply order on top of 521f9ecbb8: `dead-step5-on-fiverow.patch`, then
`dead-step6.patch`, then `devprop.patch`. All three pass `git apply --check` and apply
in a fresh 521f9ecbb8 worktree (`/tmp/zd5c`). The output and patch hashes are in
`dead-step5-on-fiverow-stack-check.txt`.

## Commit message

```
refactor(mesh-specialize): remove rejected FP8 W4 attention-input selector

The request A/B (7 alternating pairs per KV dtype, pg19-8k, MTP4) measured
BF16 0.9997 and FP8 1.0019 (slower), with IDs differing in every pair, so the
opt-in MESH_SPECIALIZE_FP8_ATTN_W4 selector and its fp8_gap_attn_t5_w4s1
kernel go. Execution reports lose verify_schedule.attention_w4; no collector
reads it. The five-row projection selector no longer declines the attention
triple when W4 was requested; that clause could only fire with the removed
selector on, so default behaviour is unchanged. The PTX loses exactly
fp8_gap_attn_t5_w4s1.

kb: asm-inventory W4 row marked removed (paragraph kept); fp8-attention-w4
finding records the REJECTED result with the A/B evidence path and a removal
note; fiverow-projection finding notes the dropped W4 clause.
```

## Gates (Carrack)

Script: `dead-step5-on-fiverow-gates.sh` (Carrack copy:
`RT/helper-d5f/dead-step5-on-fiverow-gates.sh`). It holds
`flock /tmp/mesh-specialize-build.lock` and uses `CARGO_TARGET_DIR=RT/tmp/target-d5f`.
It sets `CUDA_VISIBLE_DEVICES=''`, does not take the GPU lock, and runs no CUDA. It
extracts `git archive 521f9ecbb8` fresh into `tree-base` and `tree-step5` and applies
the patch (sha256 `4ece670a8dcb...`) to `tree-step5`. Logs are copied to
`dead-step5-on-fiverow-gates/`.

| Gate (base+step5) | Result |
| --- | --- |
| `cargo fmt --all --check` | PASS (empty output) |
| `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1845 passed, 0 failed, 1 ignored. The 2 `attention_w4` unit tests are gone with the selector, and the fiverow tests still pass. |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (exit 0). The only warnings are workspace manifest lints (`package.homepage`, `[lints]`). |
| sm_120a PTX build, base and step5 (headbundle2 recipe) | PASS for both. Both builds print the same 7 nvptx warnings that predate this change. |

## PTX proof

- The `.visible .entry` lists have 311 entries on the base and 310 with step 5
  (`entry-diff.txt`):
  ```
  144d143
  < fp8_gap_attn_t5_w4s1
  ```
- Raw byte comparison shows the file sha256 differs, and so do 168 of the 317 common
  functions (`func-compare-raw.txt`). Every difference comes from module-wide
  ordinals that shift when one function is removed:
  - block labels `$L__BB<fn>_<n>`
  - `__local_depot<fn>`
  - the codegen-unit hash in `anon_$_<hash>_$_N` constant names, whose contents are
    identical.
- After masking only those three ordinals (`ptx-func-compare.py --normalize`), all
  317/317 common functions are byte-identical. The preamble, which holds the globals
  and the anonymous constant data, is identical too, and the only function removed is
  `entry fp8_gap_attn_t5_w4s1` (`func-compare-normalized.txt`).
- On the whole normalized file, the diff is one deleted hunk, base lines
  310749-311492: the `fp8_gap_attn_t5_w4s1` function from its `.globl` comment to its
  closing brace (`normalized-whole-file.diff`).
