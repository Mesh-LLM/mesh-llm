# Fast verify default; ordinary-exact becomes an opt-in (2026-11-13)

Status: host code and tests only. Uncommitted, on top of the batch 1 and 2 working tree (content equal to
candidate 67a271ea6). No GPU run of this change.

## Decision and reason

The user decided on 2026-11-13 ("Verify: Fast default") that the product's default target verify is the
pre-merge NInfer-style fast schedule. The ordinary-exact policy and the exact shared-token kernels from
batches 1 and 2 remain available as an opt-in.

The lead measured on Carrack GPU0 with candidate 67a271ea6d, bf16 KV, MTP4, 8192 in / 256 out (spot-check
attempt 0004 job, one run per arm, under nsys). Root: `$RT/evidence/best-exact-nsys-galaxy-20261113-v1`.

| Arm | Selection | Decode tok/s (`repetitions[0].decode_tokens_per_second`) |
| --- | --- | --- |
| `B-fast-nonexact` | four GDN keys explicitly `off` (the fast schedule) | 178.10 |
| `E-best-exact` | binary-default ordinary-exact plus `VERIFY_SHARED_FP8_ADD=on` | 143.75 |
| NInfer (lead's reference) | | 171 |

Even with every batch 1 and 2 shared kernel, the exact path is about 19% slower than the fast path.
Separately, the batch-2 A/B (`shared-verify-model-ab-galaxy-20261113-v2`) measured 140.13 tok/s for the
batch-2 default arm and 144.08 tok/s for all new children together.

## Policy after the change

`src/kernels/canonical_target/ordinary_verify_policy.rs`.

| Startup environment (the four GDN keys) | Policy | Lifts in/out/MLP/attention | `ordinary_verify_policy` marker | Shared children |
| --- | --- | --- | --- | --- |
| all unset (**binary default**) | `Fast` | off/off/off/off | **absent** | inert. Absent keys stay off, and explicit `on` is a startup error because the parents are off |
| all four `on` (**the opt-in**) | `Diagnostic`, `ordinary_exact()` | on/on/on/on | `selection:"diagnostic"`, `source:"explicit-selectors"`, all true | SwiGLU, down, FP8 and FP8 add default on. Split and attention stay explicit opt-in |
| any other explicit combination | `Diagnostic` | as given (parent rules unchanged) | `diagnostic`, as given | inert unless explicitly `on`, which needs the input/output/MLP parents (attention also needs its parent) |

The opt-in reuses the existing explicit-selector path, and no new key was added. Enable ordinary-exact
with the shared kernels using:

```
MESH_SPECIALIZE_GDN_CANONICAL_INPUT=on MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT=on \
MESH_SPECIALIZE_GDN_VERIFY_MLP=on MESH_SPECIALIZE_GDN_VERIFY_ATTENTION=on
```

`MESH_SPECIALIZE_CANONICAL_TARGET` must stay off, which is its default. That selection gets shared SwiGLU,
down, FP8 and FP8 add by default, and `=off` on any child restores its token rows. Add
`MESH_SPECIALIZE_VERIFY_SHARED_NVFP4_SPLIT=on` and/or `MESH_SPECIALIZE_VERIFY_SHARED_ATTENTION=on` for the two
remaining children, which keep their batch-2 status (split not faster on the GPU, attention slower).
`VERIFY_SHARED_FP8_ADD` is now default on under the opt-in, because the lead's best-exact arm uses it and
`shared-verify-exact-checks-galaxy-20261113-v2/fp8-add.json` reports `all_passed:true`.

The `binary-default` ordinary-exact marker no longer exists. Under the opt-in, the marker is the existing
four-true diagnostic marker. Its bytes are pinned by
`exact_opt_in_marker_bytes_are_fixed_and_independent_of_shared_children`.

## Score dispatch (C2) and the fast default

There is no marker by default, so `score-dispatch.jq` takes its existing unmarked branch with
`$exact = false`. No reviewed gate changes for the policy itself. The reviewed rule cannot admit the fast
default in verify mode, however. That branch was written on 2026-10-25 (9bb978b5d), when
`MESH_SPECIALIZE_VERIFY_FP8_PAIR` defaulted on (w21, 2026-10-12) and every T5 K5120 GDN/attention
projection took `fp8_a16_small_t_w16s1` or its pair. On 2026-10-30, 40c494c4b made
`MESH_SPECIALIZE_FIVEROW_PROJ` default on. It replaces exactly those launches with the bit-identical
`fp8_a16_small_t_w4v16_segments` and lowers `selected_fp8_w16s1` and `fp8_pair.launches` by the replaced
count (see [five-row projections](fiverow-projection-20261030.md)). The pair default itself is unchanged
(`fp8_pair.rs`: `None => on`). In the real reports, every pair and w16s1 launch is now taken by five-row.

- v1c rescore (7ef2884cb6, unmarked): 12/12 verify on/repeat reports fail only on `selected_fp8_w16s1 == 0` and
  `fp8_pair.launches == 0`, with five-row GDN/attention enqueues of 470016/156672 at 512. Setting both counters
  to 1 admits all 12.
- `B-fast-nonexact` (67a271ea6d, MTP4): w16s1 0, pair 0, w8s2 144, five-row 96/32, SIMT 216, and every
  other required verify counter positive.

`MESH_SPECIALIZE_VERIFY_FP8_PAIR` is therefore not the cause; it is default on and resolved. The fast
default fails the reviewed rule because the rule predates the five-row default. There are two consistent
fixes, both of which need the lead's decision:

1. **Correct the dispatch rule** (reviewed change; APPLIED, see below). When `fiverow_projection.requested == "on"`, require it
   to be resolved with GDN and attention enqueues > 0, in place of `w16s1 > 0 and fp8_pair.launches > 0`.
   Otherwise keep the old pair. Draft: `.omo/notes/fast-default-revert/score-dispatch.proposed.diff`. It
   admits all 24 real v1c rows and the legacy fixture, and it rejects 9 of 10 adversarial mutations. The tenth
   (five-row off with w16s1/pair present) is correctly admitted.
2. **Make the scored configuration meet the old rule** with `MESH_SPECIALIZE_FIVEROW_PROJ=off` in the quality
   candidate. That no longer scores the shipped default, and it is a selector the runner's candidate allowlist
   rejects (only the four GDN keys and `ATTENTION_PREFILL_SLICED` are admitted). Not recommended.

Recommendation: option 1. The five-row path is a promoted EXACT default with its own operator check, and it
is bit-identical to the w16s1 chains the rule meant to prove.

### Dispatch-rule correction (applied 2026-11-13, lead-approved)

The lead approved option 1 on 2026-11-13, under the user decision "Lead approves all". The lead checked the
rule against the real `B-fast-nonexact` report: five-row requested `on`, resolved, classification EXACT, GDN/attention
enqueues 96/32, w16s1 0, pair 0, and the corrected rule admits it.
`evidence/parity4-20261025/score-dispatch.jq` now carries the rule. Its sha256 changes from
`9029c31d49ab36a791cdc8db1d47b5dc5b4194bfa3aace305e8687982d1d351b` to
`c3ae93af346260c998d6b9cc58ef64b7c0aa27d522a0cd58519935f5e39ff0e4`.

Cause of the drift: the unmarked verify branch was written in 9bb978b5d (2026-10-25), when every T5 K5120
GDN/attention projection ran `fp8_a16_small_t_w16s1` or its pair. Then 40c494c4b (2026-10-30) made
`MESH_SPECIALIZE_FIVEROW_PROJ` the default. Five-row replaces exactly those launches with the bit-identical
`fp8_a16_small_t_w4v16_segments` and lowers `selected_fp8_w16s1` and `fp8_pair.launches` by the replaced count. The
rule was not updated with that promotion. Every unmarked verify report since 40c494c4b therefore failed it, including
the 12 v1c verify rows. The ordinary-exact default (df2429150) hid this because its marker routed scoring through
`$new_default`, which skips those counters.

The new rule applies only to unmarked verify scoring (`$mode == "verify"` and not `$exact`):
- With `verify_schedule.fiverow_projection.requested == "on"`, it requires five-row `resolved` with GDN and
  attention enqueues > 0, in place of `selected_fp8_w16s1 > 0` and `fp8_pair.launches > 0`.
- Otherwise it keeps the original pair requirement, so the five-row-less fixture still admits.

All other verify requirements are unchanged (`handles_resolved`, NVFP4 SwiGLU, the three epilogues, the FP8 KV
`kv_fp8_verify_v2`). The C1/C2 tooling that pins the predicate was re-pinned in new versioned files:
- the runner-v13c tree, with fixture `score-dispatch-fixture-fiverow.json` (a real v1c fp8/512 verify report);
- the admission overlay `runner-v11-df2429150-v3`;
- env v4 `C1ENV_SCORE_DISPATCH_SHA256`;
- `c2-nll-rescore-fast-v1f.sh` and `c2-verify-smoke-fast-v2.sh` `DISPATCH_SHA256`;
- `current-nll-quality-rows-fast.py` `DISPATCH_SHA256`.

These live under `.omo/notes/fast-default-revert/` (see its `PROGRESS.md`).

## Tests

- `absent_is_the_fast_default_and_explicit_all_on_is_the_exact_opt_in`.
- `fast_default_emits_no_marker_and_explicit_keys_emit_the_diagnostic_marker`.
- `exact_opt_in_marker_bytes_are_fixed_and_independent_of_shared_children`.
- `shared_children_are_inert_under_the_fast_default_and_default_on_only_under_exact`.
- `gdn_canonical_input` and `canonical_target/verify_shared` report tests accept an absent marker.
- `verify_shared` default-on table now includes FP8 add.

## Not done

- No GPU run, rescore or quality row on this binary.
- The C1/C2 runner, collector, staging, rescore, smoke, exporter and diagnostic scripts now exist as new
  versioned files (no Carrack writes); `.omo/notes/fast-default-revert/PROGRESS.md` and
  `final-queue-df2429150-v4.md` list them.
- This is a new binary, so C1 needs a new fast product build, new traces (collect-v9) and new family collections
  (chain v13). The running chain v12 collections (collect-v7, ordinary-exact receipts) cannot admit it.
