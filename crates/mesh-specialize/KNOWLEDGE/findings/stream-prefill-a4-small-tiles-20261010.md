# A4 small-token prefill tiles (2026-10-10)

NInfer d44ab584 routes A4 linear and SwiGLU prefill of up to 32, 64 and 96
tokens to M32, M64 and M96 cp.async MMA tiles. We only had the 128- and
256-token tiles, so short prompts and chunk tails padded to 128 tokens.

`kernels/nvptx/nvfp4_a4_small.rs` adds `nvfp4_a4_{linear_add,swiglu}_prefill_t{32,64,96}`
with the same arguments, MMA, K order and epilogues as the t128 kernels.
`stream_forward/nvfp4_a4_tile.rs` routes forwards of at most 32 rows to t32 and
at most 64 rows to t64. `MESH_SPECIALIZE_NVFP4_A4_SMALL=off` keeps the t128 route.

| Rows (story-128 prefix) | t128 tok/s | small tile tok/s | Change |
| --- | --- | --- | --- |
| 32 | 1102 | 1208 (t32) | +9.6% |
| 64 | 2141 | 2168 (t64) | +1.3% |
| 96 | 3082 | 2907 (t96) | -5.7%, not routed |

Tokens were identical between arms at every size (32 rows `812113f9`, 64 rows
`c52dab37`, 96 rows `a9099b23`). Memcheck, synccheck and racecheck on the t32
and t64 kernels with 32- and 64-row prompts all exited 0.

The t96 kernel stays in the PTX but is not routed. The 106-token story-128
prompt still uses t128.

Evidence: [stream-prefill-a4-small-tiles-20261010](../evidence/stream-prefill-a4-small-tiles-20261010/).

Source removed in this change (refactor(mesh-specialize): remove unrouted M96 NVFP4 A4 prefill entries); see git history.
