# Native attention Q/gate layout (2026-10-10)

NInfer stores the fused attention `q_proj` parent as all 6,144 query rows
followed by all 6,144 gate rows. The loader used to reorder those rows per head
(`[q 256 | gate 256]` for each of 24 heads) through `Transform::Rows`. It now
binds the parent unchanged (`Transform::Copy`), and every consumer reads the
NInfer order:

- `attention_qk_prepare` (and its graph-position variant) reads head `h` of row
  `r` at `r * 2 * heads * width + h * width`, and its gate `heads * width` later.
- `reference/attention_prepare.rs` uses the same indexing.
- The native MTP draft copies the Q half and the gate half of its QKV output as
  two contiguous blocks (`query_then_gate`), and the MTP view selection maps
  rows as query rows then gate rows.

The projection arithmetic is unchanged; only the output column order of the Q
projection moved, so tokens stay identical.

## Results (Carrack, RTX 5090, `native-attention-qgate-layout-20261010/`)

| Check | Result |
| --- | --- |
| Bisect, first 8 tokens | unchanged |
| Decode 256 tokens | story-128 `e3266aa9` 63.06 tok/s, pg19-512 `44ce928a` 62.93 tok/s |
| Prefill | pg19-512 `fc866aa3` 8,372 tok/s, story-128 `f85b8435` 3,375 tok/s |
| MTP4 256 tokens | pg19-512 `b6696b46` 115.8 tok/s, story-128 `2ccc9624` 90.1 tok/s, chain equal |
| Sanitizers (`attention_qk_prepare`, decode path) | memcheck 0, synccheck 0, racecheck 0 |

With the GDN convolution change, the loader no longer reorders any NInfer
tensor: every view is a byte range of the artifact. The NVFP4 gate/up halves
are still bound as two views of one parent, which matches NInfer's paired-row
access (gate row `r` and up row `r + 17408`).
