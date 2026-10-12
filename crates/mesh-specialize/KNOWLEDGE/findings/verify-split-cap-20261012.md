# Verify fine-split cap above 85

Status: Negative. `MESH_SPECIALIZE_VERIFY_ATTENTION_MAX_SPLITS` stays at 85 (commit 518bb7505).
Evidence: KNOWLEDGE/evidence/verify-split-cap-20261012/ (w35, MTP4, OUT=256, device pool on).

w34 profiles showed `attention_split_fine_bf16` growing from ~92 us to ~300 us per launch between 2K and 8K context, so raising the split cap looked like the way to parallelize long-context verify attention.

| Arm | Prompt | tok/s | Acceptance | Round ms | md5 |
| --- | --- | --- | --- | --- | --- |
| 85 (default) | pg19-512 | 169.87 | 0.587 | 19.7 | 8c845ed3 |
| 85 | wiki-2k | 173.55 | 0.668 | 21.2 | 4d9b66d0 |
| 85 | pg19-8k | 97.24 | 0.443 | 28.5 | 0c45fc34 |
| 340 | pg19-512 | 169.49 | 0.587 | 19.8 | 8c845ed3 |
| 340 | wiki-2k | 188.26 | 0.762 | 21.5 | 1501963a |
| 340 | pg19-8k | 97.83 | 0.473 | 29.6 | 91b9a77f |
| 512 | pg19-8k | 85.86 | 0.431 | 31.7 | 343ccf2b |

Round ms = 1000 * (1 + 4 * acceptance) / tok/s. With more splits the rounds get slower, not faster. The wiki-2k throughput rise comes from changed merge order shifting acceptance, not from cheaper rounds.

Rule: long-context verify attention is not limited by split count. Look at per-CTA work instead: the scalar per-key softmax loop and single-buffered 16-key K/V staging in `attention_split.rs`.
