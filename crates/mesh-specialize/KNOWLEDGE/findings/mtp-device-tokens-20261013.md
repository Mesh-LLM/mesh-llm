# Device-side native MTP draft token chain

Status: Opt-in (`MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on`, 1458facd5); re-measurement of the hardened version pending (w74).
Evidence: `KNOWLEDGE/evidence/mtp-device-tokens-20261013/` (w72 run, and `device-tokens.patch`, the first version as measured).

Each M=1 draft step used to read its proposal back to the host: a context synchronize, a 16 B download, then a pageable token upload for the next step. With the switch on, the selector leaves its record in a device slot. A one-thread `native_mtp_proposal_token` kernel maps the shortlist row to the target id with a range check (a nonfinite or out-of-range record writes token 0 and an error flag), the next step's embedding reads the id from the slot, and the round downloads every slot once before verify.

w72 measured the first version, whose lookup reused `embedding_norm_bf16` and could read out of bounds on all-nonfinite logits. Order def / dt / dt2 / def2, MTP4, OUT=256:

| Prompt | Draft ms/round off / on | Steady tok/s off / on | Full sequence ms off / on | md5 |
| --- | --- | --- | --- | --- |
| pg19-512 | 2.049 / 1.978 | 183.8 / 184.5 | 1443.9 / 1438.6 | 8c845ed3 |
| wiki-2k | 2.065 / 1.994 | 194.6 / 195.4 | 1496.0 / 1490.6 | 4b6b19b4 |
| pg19-8k | 2.135 / 2.067 | 135.3 / 135.8 | 2685.3 / 2678.8 | 343ccf2b |

Tokens, rounds and acceptance are identical in every sample. The teacher still reads its proposal on the host.
