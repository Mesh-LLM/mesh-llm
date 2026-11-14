# Ordinary-exact shared-weight verify children (2026-11-13)

Status: shared SwiGLU becomes the default. Shared down and shared FP8 are wired but stay default-off. This change has
not been built into a product or run on a GPU. The zero-tolerance operator checks below are written, and the lead
runs them on Carrack. The code is uncommitted on top of HEAD 7a1fcb4af (`codex/issue-1393-feasibility`). This is
design steps 1 and 2 of `.omo/notes/ordinary-exact-fast-verify/DESIGN.md`.

## Measurement that motivated the default (reported by the lead, not re-run here)

Carrack, current product, bf16 KV, MTP4, 8192 in / 256 out, default ordinary-exact policy with
`MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU=on`: decode went from 85.12 to 118.48 tok/s. All 256 tokens and
`accepted_per_round` matched the control, the policy marker stayed `ordinary-exact`, and there were 168 shared
SwiGLU enqueues. Root: `$RT/evidence/shared-swiglu-ab-galaxy-20261113-v1`
(`$RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`).

## Selectors

The three children all live in `src/kernels/canonical_target/verify_shared.rs`. They share one parser. Each accepts
only `off` or `on`, and anything else fails startup, including non-Unicode values. `on` requires the input, output and
verify-MLP parents to be on and full canonical (`MESH_SPECIALIZE_CANONICAL_TARGET`) to be off. An absent key turns
the child on only when it defaults on, the policy is the binary-default `OrdinaryExact` (all four policy keys
unset), and full canonical is off. A diagnostic policy, meaning any explicit policy key, never inherits a default.

| Env | Default | Kernels | Site |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU` | **on** under binary-default ordinary-exact; explicit `off` restores `nvfp4_swiglu_a16_token_rows_k5120` | `nvfp4_swiglu_shared_t1..t5`, `handles[rows-1]`, grid `[2176,1,1]` | `canonical_target/mlp.rs::verify_mlp`, index 0 |
| `MESH_SPECIALIZE_VERIFY_SHARED_DOWN` | off | `nvfp4_down_shared_t1..t5`, grid `[320,1,1]` | `verify_mlp`, index 1 (replaces `nvfp4_a16_linear_add_token_rows_k17408`) |
| `MESH_SPECIALIZE_VERIFY_SHARED_FP8` | off | `fp8_a16_shared_tokens` (N 5120/10240/17408) and `_r80` (N 6144), rows 4..5 only. N 12288/1024 and rows 2..3 stay on `fp8_a16_token_rows` | every ordinary-verify FP8 projection: GDN QKV/Z, attention Q/K/V, FP8-MLP gate/up, all through `Enqueue::ordinary_fp8_projection` |

The FP8 width table (`fp8_build`) is the measured canonical table, moved next to the policy so that canonical and
ordinary-exact share it. The ABI is the token-row eight-word ABI. Only grid Y collapses to 1. A selected child with
missing handles is a startup error. It never falls back silently to token rows.

## Policy marker and report

The `ordinary-verify-policy-v1` marker is unchanged. It reads only the four policy keys, and a host test pins its
exact serialized bytes for the default (`ordinary_verify_policy.rs`,
`default_marker_bytes_are_fixed_and_independent_of_shared_children`). The report additions are additive only:

- `canonical_input.verify_mlp.shared_swiglu` keeps `env`, `requested`, `handles_resolved`, `kernels` and `enqueues`,
  and gains `selection` (`shared-tokens` or `token-rows`) and `source` (`binary-default` or `explicit-selector`);
- new `canonical_input.verify_mlp.shared_down` and `canonical_input.shared_fp8` objects with the same fields.

The existing call-site counters (`verify_mlp.nvfp4_swiglu_enqueues`, `qkv_enqueues` and the others) still count on
the shared path, so `score-dispatch.jq` `exact_counts` is unaffected.

Consumer impact: `.omo/notes/pending-eager-*.sh` and `racecheck-default-policy-collect-v2.sh` assert
`shared_swiglu.requested == false` for default runs. Under the new default they must set
`MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU=off` or accept `true`. `current-identity-diagnostic.sh` already exports an
explicit value (`off` unless `IDENTITY_SHARED_SWIGLU=on`).

## Zero-tolerance operator checks (written, not run)

For every case, the per-row single-token M1 kernel is launched once per active row, the token-row lift once, and the
candidate once. Every output bit is compared three ways: token-row against M1, candidate against M1, and candidate
against token-row. Each case runs two variants (poison 0xff, and poison 0xa5 with the token order reversed) and
also checks guards, input and weight immutability, poisoned unused rows, finiteness, the permutation, and the
existing FP64 oracle. The oracle never waives a bit mismatch. `MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety` selects
the bounded sanitizer subset.

| Command | Coverage |
| --- | --- |
| `verify-shared-swiglu-exact-check` | `cuda/canonical_nvfp4_rows_trial/three_way.rs`. N 8, 136, 17408 at K 5120; patterns random/cancellation/boundary; capacity 1..5 x active rows 1..capacity; rejected-count guard launch per capacity |
| `verify-shared-down-exact-check` | same file. N 16, 144, 5120 at K 17408, plus the exact residual-alias run for all three kernels |
| `verify-shared-fp8-exact-check` | `cuda/canonical_fp8_shared_trial/three_way.rs`. Both builds; rows 1..5 over 6 poisoned slots; the 105-shape edge grid (N 1..33, K 256..17408) plus every model shape (10240, 6144, 17408, 12288, 1024, 5120 at K 5120, and 5120 at K 6144); raw FP32 and BF16 planes; reports whether `.maxnreg 80` is present on the `_r80` entry in the loaded PTX |

These pass only on the exact product PTX. Record `ptx_sha256` against the product's loaded PTX hash. The
`.maxnreg 80` cap exists only through `just specialize-ptx`.

## Not done

- No GPU run, sanitizer run, model identity matrix, full-logit check or 7-pair A/B for shared down or shared FP8.
  They stay default-off until those pass.
- The exact-order CPU simulator from DESIGN.md section 7.1 is not written.
- No new PTX. No `asm-inventory.md` site was added; the existing rows for the three shared families were updated
  with their new routing status.
