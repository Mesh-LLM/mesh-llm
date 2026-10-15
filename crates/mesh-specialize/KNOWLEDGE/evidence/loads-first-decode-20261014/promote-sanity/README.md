Sanity check: SWIGLU and FP8 PAIR loads-first default promotion

- Checked the staged-tree build identified as 434441ac on Carrack.
- With flags unset, selection chose nvfp4_swiglu_a16_act_ninfer_silu_loads_first and fp8_a16_decode_pair_loads_first.
- Explicit baseline selection chose the baseline kernels.
- FP8_PAIR_CODEGEN=bogus exited 1.
- DEFAULT and BASELINE identities matched at pg19-512 and wiki-2k, with mtp0 and mtp4 bf16 (256 IDs).
- 13 Linux tests passed; services were restored and health returned 200.
- Raw per-sample bench JSONs larger than 500KB are omitted and inventoried in raw-manifest.txt.
- The default change is in the still-staged decode_load_schedule.rs; it is not in HEAD yet.

Receipts and scripts are from `/home/ndizazzo/dev/mesh/worktrees/promote-sanity-20261015.26vcjn`.
