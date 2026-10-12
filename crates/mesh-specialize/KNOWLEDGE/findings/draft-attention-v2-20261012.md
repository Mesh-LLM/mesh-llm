# Lane-parallel draft attention (2026-10-12)

Status: Default since this commit. `MESH_SPECIALIZE_DRAFT_ATTENTION_KERNEL=v1` restores the scalar kernel.

Multi-row native MTP draft attention (batched draft prefill) now uses `attention_split_fine_bf16_v2`, the verify kernel, with 16-key slots.
Evidence: `KNOWLEDGE/evidence/draft-attention-v2-20261012` (w38, MTP4 OUT=256, pool default, verify attention v2).

| Prompt | Draft prefill v1 / v2 (s) | tok/s incl. draft prefill v1 / v2 | Tokens |
| --- | --- | --- | --- |
| pg19-512 | 0.059 / 0.045 | 173.7 / 175.7 | 8c845ed3 both |
| wiki-2k | 0.242 / 0.184 | 162.4 / 169.3 | 4b6b19b4 both |
| pg19-8k | 1.220 / 0.772 | 81.4 / 95.2 | 343ccf2b both |

Acceptance and target tokens are unchanged, so no quality score is needed: draft attention only affects proposals, and proposals here are identical.
Rule: at long context, draft prefill is still the largest MTP full-request cost (0.77 s at 8K); next step is a draft forward wider than 5 rows.
