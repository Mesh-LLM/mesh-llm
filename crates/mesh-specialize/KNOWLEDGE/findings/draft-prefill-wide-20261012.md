# Wide-row native MTP draft prefill

Status: Default since 9102e9add (2048 rows; `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5` restores 5-row chunks). Introduced in 31b82efad.

## Switch

`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=<n>`, an integer in `6..=2048`. Unset (default) keeps the 5-row batched prefill. Anything else (empty, `0`, `1..=5`, `>2048`, non-numeric) is a hard error at the first draft prefill. It only applies to the native MTP draft and to `MESH_SPECIALIZE_MTP_DRAFT_PREFILL=batched` (the default mode). Serial mode is unchanged.

## Design

`draft_prefill.rs` splits a P-row prompt into a wide head and a 1..=5-row tail. `wide_head(P) = P - ((P - 1) % 5 + 1)`.

- Head rows run in chunks of up to `n` rows. Each chunk is one `Draft::forward_hidden_wide`: `target_norm` over the chunk, then `Model::forward_hidden_wide`. No proposal head, no logits.
- Tail rows (1..=5) keep the existing path. The final chunk calls `Draft::forward`, so the proposal head, token and `last_hidden` handling are unchanged.
- Cursor checks use the same `base + first + count` invariant as before.

`Model::forward_hidden_wide` (`resident_native_mtp_forward/execution/wide.rs`) is the same block as `run_hidden`, with two differences:

1. Attention uses `resident_attention_core::run_prompt`. It does the same `attention_kv_append` into the draft `ResidentState` (`mtp.attention.{k,v}`), then one `attention_prompt_bf16` launch (grid `[ceil(rows/64), 24, 1]`, block 128, 98304 B dynamic shared, null raw plane). It checks 24/4/256 heads. The draft geometry is identical to the target's, so no new kernel or asm was needed. I used the non-pipelined kernel. `attention_prompt_bf16_pipelined` has the same ABI and could be swapped in after measurement.
2. Q8 projections (qkv, attention-out, gate/up, down) and the stem FC run in 5-row windows (`execution/wide_project.rs`). See "Still looped" below.

Everything else is already row-generic: embedding, `hidden_norm`/`input_norm`/`post_attention_norm`/`final_norm`, `concat_rows`, `gather_columns`, RoPE preparation (`Preparation`), `attention_gate`, `silu_mul_paired`, `residual_add`.

## Row limits found (run_hidden path)

| Op | Limit | Where |
|---|---|---|
| `Model::forward`/`forward_hidden` validation, `validate_matrix` | 1..=5 (`MAX_ROWS`) | `checks.rs` |
| Stem `matches!(rows, 1 \| 5)` | T1/T5 | `execution/stem.rs` |
| Q8 projection (qkv, mlp gate/up, attn-out, down) | T1 or T5 only; kernels `native_mtp_q8_projection_*_c4/c8` | `native_mtp_q8_projection.rs`, `launch.rs:40`, `kernels/nvptx/native_mtp_q8_projection.rs` |
| Q8 FC (stem) | T1 or T5 only; `native_mtp_q8_sliced_k_fc_c4/c8` | `native_mtp_q8_fc_operator/launch.rs:225` |
| Q8 kernels' token mapping | `token = (lane & 3) * 2 + (i & 1)`, so at most 8 columns per CTA; the MMA N tile is 8 | `kernels/nvptx/native_mtp_q8_projection.rs` |
| Draft attention (`resident_attention_core::run`) | 1..=2048 rows; split-decode kernel only for rows <= 8, otherwise exact FP64 `causal_attention_bf16` | `resident_attention_core.rs`, `attention_profile.rs` |
| NInfer prompt attention | 1..=2048 rows, 24/4/256, `past + rows <= capacity <= 262144` | `attention_prompt.rs::valid_launch` |
| Norm, embedding, RoPE `Preparation` | 1..=2048 rows | `resident_norm/extents.rs`, `resident_embedding.rs`, `resident_attention_prepare.rs` |
| Activation/gather/concat kernels | element count <= 67,108,864; at 2048 rows the largest are `silu_mul_paired` 35.6M, concat 21.0M, query/gate gather 25.2M, all within it | `activation.rs` |
| RoPE tables | uploaded once for `0..capacity`, addressed by `past * ROPE_ROW_BYTES`, so any row count works | `rope_tables` |
| KV append | 1..=2048 rows (`attention_kv_append`) | `resident_attention_core.rs` |
| Session cursor | `begin(rows)`: 1..=2048 (`MAX_ROWS` in `engine/session.rs`) | `engine/session.rs` |
| `Draft::forward` adapter | 1..=`MAX_PROMPT_ROWS`, serial per row above 5 | `draft_adapter.rs` |

New admission: `checks::validate_wide_forward` and `validate_wide_matrix` accept 1..=2048 rows. `MAX_WIDE_ROWS` (2048) lives in `resident_native_mtp_forward.rs`.

## Still looped in 5-row batches

Superseded: 47eceab93 (projections) and ee75e0e47 (FC) launch one grid over all windows. Weights are still re-read once per 5 rows. See `draft-q8-window-20261012.md` and `draft-fc-window-20261012.md`.

The Q8 projection and FC kernels have no wide variant in this crate, and the NInfer repo's wide Q8 GEMM was not ported here. So per forward:

- 4 Q8 projections + 1 Q8 FC run as `ceil(rows/5)` T5 launches each, plus a device copy of the input window and of the output window. A tail shorter than 5 re-runs the last full window and keeps only the new rows, so only T1 and T5 kernels are ever launched.
- This removes the per-chunk attention, norm, activation and cursor overhead, but not the Q8 weight re-reads: weights are streamed once per 5 rows (MLP gate/up is 34816x5120 Q8, about 178 MB), so the ceiling is the T5 projection throughput. Expect a real but limited gain. A proper win needs a wide Q8 GEMM, which the NInfer prefill folds into the target prefill.
- In the 1..4-row case (`windows(rows < 5)`), rows run one at a time with T1. This is only reachable if a wide chunk is shorter than 5 rows (the last chunk of the head).

## Arithmetic differences

Draft proposals may change (acceptance only; the target decides every emitted token):

- Attention uses the NInfer prompt kernel: BF16->FP16 rounding of V at stage, FP32 online arithmetic, versus the default exact FP64 `causal_attention_bf16` or split-decode kernel. It requires V within FP16 range.
- Q8 windows reuse the same T5 kernels, so projections are bit-identical per row to the 5-row path. The re-run tail rows are identical because rows do not interact in the Q8 kernels.
- Norms, RoPE, activations are per-row and unchanged.

## Risks

- Not compiled. First `cargo check -p mesh-specialize` may surface import or visibility errors, in `wide.rs` (parent-private modules `activation`, `attention_ops`, `checks`) and in `draft_adapter.rs`.
- GPU memory: a 2048-row wide forward allocates about 58 MB (qkv) + 143 MB (gate/up) + 21 MB (concat) + others per chunk, all temporary and freed on return. Per-window buffers add allocations (`4 * rows/5` small `Buffer::new` plus copies per forward); this may hurt at large `n` and should be measured against `n=64`.
- `Engines.module` is `stream.module` (`decode.rs:99`), the module `PromptAttention::new` loads `attention_prompt_bf16` from, so the kernel should be present. I did not check that the module is the same one when `MESH_SPECIALIZE_PROMPT_ATTENTION` is unset; a missing function would fail loudly on the first wide forward, not silently.
- `attention_prompt_bf16` needs a per-call `set_max_dynamic_shared` per call (cheap, but repeated per forward).
- Raw plane is null, so no FP32 pre-rounding output exists on this path.
- Stream/pool ordering: each launch is followed by `synchronize_unless_pooled`, as on the existing path; the per-window copies use `copy_from_at` on the same context.
- Process-fixed (`OnceLock`): changing the env var mid-process has no effect.
- Draft K/V cache contents differ from the 5-row path only by the attention arithmetic above; the cursor ends at the same prompt length.

## Verification still owed

1. `cargo check/test -p mesh-specialize` (unit tests: `draft_prefill` switch and chunking, `wide_project::windows` coverage).
2. Token-parity and acceptance on pg19-512 / wiki-2k with `n` in {64, 256, 2048} against unset.
3. Draft prefill timings vs baseline: pg19-512 45 ms, wiki-2k 184 ms, pg19-8k 772 ms, 32K 3.47 s.

## Files

- `src/kernels/cuda/stream_forward/speculation/decode/draft_prefill.rs` (switch, wide head loop, tests)
- `src/kernels/cuda/resident_speculation/draft_adapter.rs` (`Draft::forward_hidden_wide`)
- `src/kernels/cuda/resident_native_mtp_forward.rs` (`MAX_WIDE_ROWS`, `target_hidden_wide`, `forward_hidden_wide`)
- `.../resident_native_mtp_forward/checks.rs` (`validate_wide_forward`, `validate_wide_matrix`)
- `.../resident_native_mtp_forward/execution.rs`, `execution/wide.rs`, `execution/wide_project.rs`
- `src/kernels/cuda/resident_attention_core.rs` (`run_prompt`, `launch_prompt`)

No new asm or PTX: `attention_prompt_bf16` is existing (NInfer e31bc99 `prompt_bf16.cuh`, attribution in `kernels/nvptx/attention_prompt.rs`), so `KNOWLEDGE/asm-inventory.md` has no new rows (the file does not exist in this worktree).

## Measured (w54, 2026-10-12, MTP4 OUT=256, pool default)

Evidence: `KNOWLEDGE/evidence/draft-prefill-wide-20261012/`.

| Prompt | 5-row draft prefill | 2048-row draft prefill | Decode tok/s (5 / 2048) | md5 |
| --- | --- | --- | --- | --- |
| pg19-512 | 45.3 ms | 23.4 ms | 181.31 / 181.30 | 8c845ed3 both |
| wiki-2k | 183.8 ms | 91.7 ms | 192.69 / 192.66 | 4b6b19b4 both |
| pg19-8k | 770.6 ms | 369.0 ms | 133.70 / 133.64 | 343ccf2b both |

Tokens and acceptance are identical; draft prefill is about halved. The remaining
draft prefill cost is the Q8 projections, which still run in 5-row windows.
