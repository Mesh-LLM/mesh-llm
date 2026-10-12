# Native MTP draft prefill: head skip and batched default (2026-10-12)

Status: Default. Head skip on non-final draft prefill rows since 5ec8f4624;
`MESH_SPECIALIZE_MTP_DRAFT_PREFILL=batched` default since ae4ac129a (`serial` restores the old route).
GPU: RTX 5090 (Carrack GPU0). Evidence: `KNOWLEDGE/evidence/draft-prefill-batched-20261012/` (w32).

MTP4, pool on, OUT=256. `before` = pre-5ec8f4624 serial, `after` = head skip serial, `bat` = head skip batched.

| Prompt | before draft prefill | after | bat | Decode tok/s (all arms) | Token md5 (all arms) |
|---|---|---|---|---|---|
| story-128 | 72.1 ms | 44.8 ms | 11.5 ms | 124.4 | 498f1b82 |
| pg19-512 | 352 ms | 220 ms | 59 ms | 169.5 | 8c845ed3 |
| wiki-2k | 1,421 ms | 892 ms | 242 ms | 173.6 | 4d9b66d0 |

Acceptance unchanged (0.587 / 0.357 / 0.668). Batched draft rows could round differently from
single-row forwards, but tokens and acceptance were identical on all three prompts.

Rule: draft prefill was the largest full-request MTP cost (matched-runner smoke: 1.42 s at 2K vs
NInfer folding it into prefill). Running the 131,072-row proposal head on rows whose output is
discarded cost ~40%; one row per draft forward cost the rest.
