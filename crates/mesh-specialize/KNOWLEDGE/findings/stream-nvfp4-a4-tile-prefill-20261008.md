# NVFP4 A4 128-token tile for prefill (2026-10-08)

NInfer picks among several NVFP4 A4 MMA schedules by token count (`shapes/n5120_k17408.cu`:
T32R64 up to 64 tokens, T32R128, T64R128, T128R128 resident or pipelined, TMA at 1024 tokens
and above). Ours had one 256-token x 128-column tile. At 512 rows and N 5120 that is a
[40, 2] grid, 80 CTAs on 170 SMs, so half the GPU sat idle during the down projection.

This change adds 128-token variants of the plain A4 projection and the fused down-projection
linear-add: `nvfp4_a4_prefill_t128` and `nvfp4_a4_linear_add_prefill_t128`. Both share a
const-generic mainloop with the 256-token entries. Warps are laid out 4 tokens x 2 columns
(32 x 64 per warp), with 3-stage cp.async staging and 55,296 B of dynamic shared memory.
Arithmetic is unchanged. Only the tile shape differs. The fused SwiGLU kernel keeps the
256-token tile.

xtask 5b1a18b923362d4f95d27d3beeb55072cd222d521c9149159dbd9793c86b9bd0, PTX
9dc52c027a5b6e9c0800b71b395dc92246d6f223c14c058e970a4e295b648cc2. Carrack GPU0 (RTX 5090).
Evidence: [stream-nvfp4-a4-tile-20261008](../evidence/stream-nvfp4-a4-tile-20261008/).

## What changed

| Env | Default | Alternatives | Applies to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_NVFP4_A4_TILE` | `auto` | `t128`, `t256` | NVFP4 A4 projections and down-projection linear-add; `auto` uses the 128-token tile up to 1024 rows (NInfer's TMA route threshold) and the 256-token tile above |

Grid [n/128, ceil(m/128)], 256 threads. ptxas: both t128 entries 168 registers, no stack
frame, no spills. The 256-token entries remain at 255 registers with no spills.

## Correctness

Generated tokens match the `t256` control exactly: story-128 and pg19-512 with 256 outputs
(forward and reverse order), and wiki-2k and pg19-8k with 2048-row chunks (the `t128` override
against the `auto` default there). The output is bit-identical, so no quality-gate score run
was needed.

compute-sanitizer with kernel filter `nvfp4_a4_prefill_t128|nvfp4_a4_linear_add_prefill_t128`
on story-128: memcheck 0 errors, synccheck 0 errors, racecheck 0 hazards (0 errors, 0 warnings).

## Performance

Prefill tok/s across repetitions and both orders.

| Prompt | `t256` | `auto` (default) | Change |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 2248-2249 | 2640-2642 | +17% |
| pg19-512 | 6195-6233 | 6926-6968 | +12% |

With 2048-row chunks, `auto` uses the 256-token tile. Forcing `t128` there is slightly slower:
wiki-2k 7765-7777 against 7806-7815, pg19-8k 7201-7213 against 7251-7258. That matches the
1024-row switch. Decode is unchanged (62.2-62.4 tok/s).

## Profile after the change

pg19-512 prefill: 1230 launches, 76.0 ms (85.0 ms before). The down-projection linear-add
went from 18.1 ms (grid [40, 2]) to 9.5 ms (grid [40, 4]). story-128: 42.3 ms. The largest
remaining kernels are `nvfp4_a4_swiglu_prefill` (21.0 ms, still on the 256-token tile) and the
FP8 A8 projections (grids 320/640/384/768/64, about 26 ms combined). A 128-token SwiGLU tile
and NInfer's smaller A8 schedules are the next candidates.
