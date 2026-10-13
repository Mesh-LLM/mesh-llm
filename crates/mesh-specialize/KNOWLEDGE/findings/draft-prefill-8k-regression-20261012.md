# Wide draft prefill slows 8K MTP rounds

Status: Fixed by b2b32b78b (the device pool no longer parks allocations above 64 MiB). The wide-row draft prefill default (9102e9add) stays.

- Model: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0), SM120a
- Commit under test: 58edcca32 (defaults include wide draft prefill and the windowed Q8 projection 47eceab93)
- Repro: `ORDER="def= r5=MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5 def2= r52=MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5" SPEC=mtp4 OUT=256 PROMPTS=pg19-8k bash /tmp/spec.sh`
- Evidence: `KNOWLEDGE/evidence/draft-prefill-8k-regression-20261012/`

| Arm | pg19-8k MTP4 tok/s | Acceptance | Derived round |
| --- | --- | --- | --- |
| wide rows (default) | 122.7 | 0.431 | 22.2 ms |
| 5-row legacy | 133.7 | 0.431 | 20.4 ms |

Tokens and acceptance are identical, and `verify_argmax_chain_equal` is true in both arms. wiki-2k is unaffected (192.6 vs 192.7 tok/s).

At 8K the wide path saves about 460 ms of draft prefill (770 ms to 312 ms) and costs about 130 ms over roughly 74 rounds, so the full request is still faster.

Leading hypothesis: the wide path allocates large one-shot buffers (hundreds of MB at 8K rows) that the device pool parks. They fill the 1 GiB cap with sizes the round never reuses, so later round buffers fall back to synchronizing `cuMemFree`. b2b32b78b stops parking allocations above 64 MiB.

## Pool cap result (w62)

| Prompt | Before cap | With cap | md5 |
| --- | --- | --- | --- |
| pg19-512 | 181.0 | 181.3 | 8c845ed3 |
| wiki-2k | 192.6 | 192.7 | 4b6b19b4 |
| pg19-8k | 122.7 | 133.65 | 343ccf2b |

Draft prefill is unchanged (19.8, 77.6 and 311 ms). The 8K round cost is back to the 5-row level, and wide draft prefill keeps its 460 ms saving. The hypothesis held: oversized one-shot buffers were filling the pool cap.

Rule: the device pool only parks allocations a round can reuse. One-shot prefill buffers must be freed.
