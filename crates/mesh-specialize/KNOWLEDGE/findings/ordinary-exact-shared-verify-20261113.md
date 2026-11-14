# Ordinary-exact shared-weight verify children (2026-11-13)

**Superseded default (later on 2026-11-13).** Per the user decision, see
[fast verify default](fast-verify-default-20261113.md). The binary default is now the fast verify path, which
has no policy marker and leaves every child below inert. The "binary-default ordinary-exact" policy described
here is now the explicit opt-in, with all four GDN keys `on`. Under the opt-in, SwiGLU, down, FP8 and FP8 add
default on, and the marker is the four-true `diagnostic` marker. The rest of this entry is unchanged history.

Status (batch 2, below): shared SwiGLU, shared down and shared FP8 are all the default. Batch 1 made
shared SwiGLU the default and wired down/FP8 default-off. This change has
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

## Batch 2 (2026-11-13, uncommitted on top of batch 1)

Batch-1 GPU results, reported by the lead on Carrack with candidate 897f4d42b (not re-run here): the three-way
checks gave 0 in every mismatch counter (SwiGLU 135 cases/810 counters, down 135/810, FP8 1120/13440, and the
loaded `_r80` carried `.maxnreg 80`). bf16-mtp4 8192: swiglu-off 85.08, default 118.52, + shared down 130.40,
+ shared down and FP8 139.90 tok/s, with all 256 tokens and `accepted_per_round` identical. NInfer is at 171.

### Defaults

`MESH_SPECIALIZE_VERIFY_SHARED_DOWN` and `MESH_SPECIALIZE_VERIFY_SHARED_FP8` now default **on** under the same
rule as SwiGLU: the key is absent, all four policy keys are unset, and full canonical is off. Explicit `off`
restores token rows. Any explicit policy key still disables the default. The marker bytes are unchanged
(pinned by `default_marker_bytes_are_fixed_and_independent_of_shared_children`, which now also covers the three
batch-2 env names).

### New default-off children (explicit `on`, same parent rules)

| Env | Kernels | Applies | Check |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_VERIFY_SHARED_NVFP4_SPLIT` | `nvfp4_swiglu_shared_split_t5` grid `[4352,1,1]`, `nvfp4_down_shared_split_t5` grid `[640,1,1]` | 4-5 rows; replaces whichever of shared SwiGLU/down is selected; needs one of them resolved | `verify-shared-nvfp4-split-exact-check` |
| `MESH_SPECIALIZE_VERIFY_SHARED_FP8_ADD` | `fp8_a16_add_shared_tokens_k6144` (GDN and attention output add), `_k17408` (FP8-MLP down), grid `[320,1,1]` | 4-5 rows; through `Enqueue::ordinary_fp8_add` | `verify-shared-fp8-add-exact-check` |
| `MESH_SPECIALIZE_VERIFY_SHARED_ATTENTION` | `attention_split_shared_bf16_v2[_position]`, grid `[4,slots,1]`, then the unchanged `attention_split_reduce_bf16` | ordinary-exact verify attention with BF16 KV; also requires the attention policy parent | `verify-shared-attention-exact-check` |

The report adds `verify_mlp.shared_nvfp4_split`, `shared_fp8_add` and `split_attention.canonical_shared`, each with
the same fields as the batch-1 children. A selected child with missing handles is a startup error.

### Exactness arguments

- **NVFP4 split.** Two warps own the same channel (SwiGLU) or channel pair (down). The even warp runs the unchanged
  T3 program on tokens 1-3. The odd warp runs the unchanged T2+prefetch program on tokens 4-5, with input,
  residual and output rebased by three rows. Each token's lane slice, phase order, chain map, reduction and
  epilogue are identical (design invariants 1-4). The T1..T5 bodies were moved into `channel_tokens` /
  `pair_tokens`. After label normalization the PTX of T1/T2/T4/T5 is identical to the baseline. T3 differs only in
  the order of two `cvta` instructions and in register numbers, and all of its arithmetic lines are identical.
  *Why it is shipped:* design 1(e)/3 predicts 121 -> ~75 us (SwiGLU) and 62 -> ~40 us (down) at T5, because the
  235-register single-warp T5 runs at 1 CTA/SM. That gain is beyond the current shared kernels. It is a
  register/occupancy prediction, **not measured**, so the selector stays off until a GPU A/B shows the gain.
- **Shared FP8 add.** This is `mainloop_static::<K>` with the four code packs of each rolled iteration loaded once.
  Each active token then loads its own two activation vectors and calls `accumulate_rows` for phase 0 and then
  phase 1, exactly as M1 does. The epilogue is `linear_add_static`'s, with constant row indices:
  `warp_reduce_sum(chain_total)`, then `fma.rn(total, scale, residual)`, with the residual read immediately before
  the write of the same element by the same lane (so the exact alias stays legal). PTX: 0 local, 0 shared.
- **Shared-cache attention: exact, by construction.** Both pitfalls from design 5(b) are avoided. Token z
  recomputes its own `tiles_z`, `active_z` and `[begin_z, end_z)`, and at tile t it calls the unchanged `State::<1>`
  `scores`/`update`/`accumulate` only when it owns t, with its own `Inputs` (Q row, `past+z`) and its own
  `count_z = min(32, total_z - start)`. The shared tile is zero-filled from `past+T`. Keys in `[past+z+1, past+T)`
  reach token z only as scores that `update` masks to -inf, and its PV loop never reads them, so they contribute
  nothing. Splits at or past `active_z` write token z's neutral record via `clear_inactive`. The per-token loops use
  literal indices, so the five `State<1>` values live in registers: the first build had a 1,096 B local depot,
  and the final PTX has 0 local bytes.

### GPU check commands (not run; Carrack only)

```
xtask specialize verify-shared-nvfp4-split-exact-check --ptx $PTX --device 0 --output split.json
xtask specialize verify-shared-fp8-add-exact-check     --ptx $PTX --device 0 --output fp8-add.json
xtask specialize verify-shared-attention-exact-check   --ptx $PTX --device 0 --output attention.json
```

Each check runs M1 once per active row, the token-row/canonical lift once, and the candidate once. Comparisons are
zero tolerance across all three pairs, and for attention they cover every partial record word as well as the
final BF16/FP32. Each check also verifies guards, extra-CTA exits, poison and permutation (NVFP4/FP8), and the
exact residual alias (down, FP8 add). `MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety` selects the bounded sanitizer
subset. The split check adds the single-warp T5 as a fourth bitwise witness.

### Collector

`.omo/notes/racecheck-default-policy-collect-v8.sh` is collect-v7 with only the shared-child receipt rule
inverted. Shared SwiGLU, shared down and shared FP8 must each be requested, `shared-tokens`, `binary-default`,
resolved, and enqueued > 0. The split and FP8-add children must be off with 0 enqueues. Its test,
`.omo/notes/test-racecheck-default-policy-collect-v8.py` (7 cases), passes the new default, rejects the old one,
and proves that v8 differs from v7 (sha `fb08c536...`) only inside the marked blocks.

### Not done

There was no GPU run, sanitizer run, ptxas resource receipt or model A/B for any batch-2 entry. The split's speed
gain is a prediction. The exact-order CPU simulator (design 7.1) is still not written.
