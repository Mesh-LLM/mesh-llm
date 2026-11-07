# Ordinary-arithmetic GDN verify lifts (2026-11-07)

Status: UNQUALIFIED. The code is uncommitted on top of HEAD 4a3814634 (branch `codex/issue-1393-feasibility`).
Nothing has been built, run on a GPU, sanitized, quality-scored or timed for this exact change. Every claim below
comes from reading the source.

## What it is

Six default-off selectors let a target verify forward with 2..5 rows use the existing token-row PTX entries instead
of repeating the ordinary M1 kernels once per row. They do this without turning on the full
`MESH_SPECIALIZE_CANONICAL_TARGET`. When full canonical is on, it takes precedence. The intended arithmetic is the
ordinary M1 arithmetic, applied per token row.

The env names are declared at `crates/mesh-specialize/src/kernels/canonical_target.rs:6-11`. Each one accepts only
`off` or `on`, and anything else fails startup, including non-Unicode values. Each getter caches its value in a
process-wide `OnceLock`.

| Selector | Resolver | Requires | Routes to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_GDN_CANONICAL_INPUT` | `canonical_target.rs:114` parse, `:124` getter | nothing | GDN QKV and Z projections through `fp8_a16_token_rows`, and the serial conv through `gdn_canonical_conv` |
| `MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT` | `:134`, `:147` | input | GDN out projection plus residual through `fp8_a16_add_token_rows_k6144` |
| `MESH_SPECIALIZE_GDN_LAYER0_MLP` | `:158`, `:170` | input | layer 0 MLP, only when layer 0 is a GDN layer, through `nvfp4_swiglu_a16_token_rows_k5120` and `nvfp4_a16_linear_add_token_rows_k17408` |
| `MESH_SPECIALIZE_GDN_VERIFY_MLP` | `:183`, `:195` | input and output | every verify MLP: the NVFP4 pair above, or for FP8 layers gate and up through `fp8_a16_token_rows`, then `silu_product`, then `fp8_a16_add_token_rows_k17408` |
| `MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU` | `:211`, `:227` | input, output and verify MLP, with full canonical off | the shared-token NVFP4 SwiGLU entries inside the verify MLP |
| `MESH_SPECIALIZE_GDN_VERIFY_ATTENTION` | `:247`, `:259` | input, output and verify MLP | attention Q/gate, K and V through `fp8_a16_token_rows`, the out projection through the K6144 add entry, and the existing canonical attention entries (`fp8_kv_grouped_mma_canonical` and `_position` for FP8 KV, `attention_split_canonical_bf16_v2` and `_position` for BF16 KV) |

The row gate is `applies` at `canonical_target.rs:279`, and `input_applies` at
`crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_canonical_input.rs:312` adds the full-canonical
exclusion. Startup policy checks live in `gdn_canonical_input.rs:97` (`validate_policy`) and `:126` (`resolve`). For
example, verify MLP requires the static FP8 K17408 add (`:166-173`), and verify attention requires split-decode, plus
direct grouped decode when KV is FP8 (`:177-193`). A mismatch is a startup or forward error, never a silent fallback.

## Default behavior

Unset or `off` returns false in every parser (`canonical_target.rs:116-117`, `:136-137`, `:160-161`, `:185-186`,
`:217-218`, `:249-250`). With input off, `resolve` resolves no handles, and each hook falls through to the existing
path:

- `stream_forward/layers.rs:89` (`gdn_input_projections`), `:184` (`canonical_gdn_input`), `:314` (`gdn_output_add`)
  and `:556` (`verify_attention_add`);
- `stream_forward.rs:650-658`, where `verify_mlp` and then `layer0_mlp` are tried before `layers::mlp`;
- `stream_forward/attention_projections.rs:73`;
- `stream_forward/kv_fp8/direct.rs:150-151` and `:306-308`, and `stream_forward/split_attention.rs:251-253` with
  `split_attention/canonical.rs:7-8`, which resolve the canonical attention entries only when full canonical or
  verify attention is on;
- `stream_forward/gdn_record/canonical.rs:16`, the v2-record conv selection.

Two things do change with all selectors unset. The report gains an additive `gdn_fusion_schedule.canonical_input`
object, which says `"status": "unqualified default-off experiment"` (`gdn_canonical_input.rs:262`). And a bad value in
any of the six variables now stops startup.

One opt-in change isn't a GDN selector. Under full canonical with v2 records, the recorded conv now goes through
`canonical_conv` (`gdn_record/canonical.rs:34-39`), which increments the canonical `selections` counter
(`stream_forward/canonical_target.rs:202-203`). Before, that launch was inline and wasn't counted. Any evidence that
pins canonical `selections` for recorded runs will shift.

## Tests

All host-only. None has been run for this change, because Cargo wasn't available in this pass.

- Parsers: `canonical_target.rs:284` onward, 13 tests covering default off, explicit `off`, every parent
  combination, bad spellings and non-Unicode values.
- Handle resolution, report counters, dispatch predicates and launch ABI words: `gdn_canonical_input.rs:417` onward,
  11 tests.
- MLP role, ABI and arena disjointness: `stream_forward/canonical_target/mlp.rs:392`, `:414`, `:430`, `:470`, `:503`
  and `:589`.
- Raw-slot lifetime and arena disjointness at capacities 2..5 and 2048: `stream_forward/canonical_target.rs:343`.
- Attention projection and add ABI, and QKV plane disjointness: `attention_projections.rs:178` and `:236`.
- Existing canonical FP8 attention ABI: `kv_fp8/direct.rs:535`.

Not covered yet: the canonical-vs-gdn_input handle choice and recorded/unrecorded counting in `canonical_conv`
(`stream_forward/canonical_target.rs:196-212`), the `verify_mlp` over `layer0_mlp` precedence, and the `selections`
change above.

## What remains

No new PTX sites are added. Every kernel above already has an `asm-inventory.md` row.

Before any of these selectors can be called qualified, it still needs:

1. A build, `cargo clippy -p mesh-specialize --all-targets -- -D warnings` and the host tests. `layers.rs::gdn` sits
   right at the 200-line Clippy limit, so watch it.
2. Native identity against the ordinary default for each KV dtype (BF16, FP8) and each graph partition (graphs off,
   graphs on), with every selector combination that's meant to be used.
3. memcheck, racecheck and synccheck on those runs.
4. NLL quality rows against the default.
5. A seven-pair A/B for timing. No speedup is claimed.

The parity runner's new-default admission expects an `ordinary_verify_policy` marker
(`KNOWLEDGE/evidence/parity4-20261025/score-dispatch.jq:28-33`). Nothing in this change emits it, so a default run
of this binary won't pass that branch. That fits the selectors staying default-off, but the marker producer is still
missing.
