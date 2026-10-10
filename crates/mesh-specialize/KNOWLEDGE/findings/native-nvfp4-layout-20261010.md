# Native NInfer NVFP4 weight-scale layout (2026-10-10)

The loader used to de-swizzle NInfer's NVFP4 weight scales from the
`block_scale_k16_m128x4_v1` layout into row-major `[n, k/16]` bytes
(`Transform::NvScales`), and every kernel indexed the converted copy. The
loader now binds `{name}.weight_scale` with `Transform::Copy`, so the bytes on
the GPU are the artifact's bytes. `NvScales` is removed.

Every NVFP4 weight-scale reader now indexes the swizzled tiles directly:

    offset(row, g, k) = ((row/128)*(k/64) + g/4)*512 + (row%32)*16 + ((row%128)/32)*4 + g%4

- Device helper `swizzled_scale_offset` in `kernels/nvptx/nvfp4_linear.rs`,
  used by decode exact/prmt, decode SwiGLU A16, A4 prefill/SwiGLU/linear-add
  staging, older prefill tiles and the verify A16 NVFP4 staging.
- The TMA SwiGLU and linear-add kernels fetch whole 512-byte scale tiles. The
  host map is a rank-2 u8 view of the scale plane as 256-byte rows
  (`[256, 2*ceil(n/128)*(k/64)]`, box `[256, 8]`). The SwiGLU TMA kernel needs
  91,200 bytes of dynamic shared memory (was 87,104).
- Host references stay row-major. `nvfp4_linear_reference` gains
  `swizzled_scale_offset`, `swizzle_weight_scales` and
  `unswizzle_weight_scales`; trials upload swizzled synthetic scales and gather
  model scales for their oracles. Synthetic widths below 64 were raised to
  multiples of 64, since the layout needs `k % 64 == 0`.

## Results (Carrack RTX 5090, evidence `native-nvfp4-layout-20261010/`)

| Check | Before | Native layout |
| --- | --- | --- |
| Bisect first 8 tokens | reference | identical |
| Decode tokens story-128 / pg19-512 | e3266aa9 / 44ce928a | identical |
| Decode tok/s | 63.0 / 62.9 | 63.02 / 62.88 |
| Prefill pg19-512 tokens | fc866aa3 | identical |
| Prefill pg19-512 tok/s (TMA default) | ~7,840 | 8,235 |
| Chunk 2048 wiki-2k / pg19-8k tok/s | 9,500 / 8,664 | ~9,503 / ~8,666 (tokens identical) |
| MTP4 pg19-512 / story-128 tok/s | 113.7 / 88.3 | 113.68 / 88.36 (tokens, acceptance identical; chain equal) |

memcheck, synccheck and racecheck exit 0 on the spec path (all NVFP4 kernels)
and on a 2048-row chunk for the TMA kernels.

The swizzled scale reads did not change decode SwiGLU time (still ~80 us per
launch vs NInfer 65 us). That gap is not scale layout; NInfer also interleaves
gate and up rows in one parent, which we still bind as two row spans.
