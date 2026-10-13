# Batched GDN fold and draft-path host plumbing

Status: Default. The batched fold switch is in 5d699026f and the default is flipped in the commit that follows it. The plumbing commits are 258b6a597, 6fb796bc2, e735f7023 and 7efe92ff9. Output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/gdn-fold-batched-20261013/` (w75). `base` is the w74 binary (5d26a95d1 build, hashes in `base-hashes.txt`). `new` is b1418602c. `fold` is `new` with `MESH_SPECIALIZE_GDN_FOLD=batched`. Order is base / new / fold / fold2 / new2 / base2 for each prompt; MTP4, OUT=256.

## Diagnosis

After a partially accepted round, the target's 48 GDN layers roll back to the accepted prefix. The per-layer fold copies each layer's 3.1 MB pre-state, replays every kept row as its own pass, and rebuilds the history. That is 144–192 stream operations and 1 + rows passes over all 48 layers' state. It runs on the target's non-blocking stream without a host sync, but the teacher's proposal readback drained the whole context and so waited for it. A regression over w66 fits teacher ≈ 0.62 ms + 1.54 ms × (share of rounds with a partial accept).

## Change

`gdn_fold_batched` (`_fma` for the fused record layout) is one launch: grid `[value_heads, layers, 1]`, block `width`, 40 registers, no spills. It reads each layer's eight addresses from a per-session device table, keyed like the verify graph on the state base and extent. For each state element it loads the saved pre-state once, applies the kept rows in the same order with the same explicitly rounded instructions, and stores once. It also rebuilds the history in-kernel.

The plumbing commits validate native MTP views once instead of per forward (a 1 MiB proposal map was scanned three times plus a memcmp), cache kernel handles and launch limits per module, join an already-current context instead of pushing again, skip the one-row hidden copies, keep draft tokens on the device, and use the static-K linear-add decode.

## Result

| Prompt | Arm | Steady tok/s | Full sequence ms | Draft ms/round | Teacher ms/round | Fold ms/round |
| --- | --- | --- | --- | --- | --- | --- |
| pg19-512 | base | 183.8 | 1442.9 | 2.05 | 1.62 | 0.116 |
| pg19-512 | new | 185.1 | 1433.4 | 1.94 | 1.62 | 0.114 |
| pg19-512 | fold | 195.4 | 1360.5 | 1.93 | 0.76 | 0.001 |
| wiki-2k | base | 194.3 | 1476.4 | 2.06 | 1.46 | 0.095 |
| wiki-2k | new | 195.8 | 1466.2 | 1.96 | 1.42 | 0.098 |
| wiki-2k | fold | 204.3 | 1412.1 | 1.95 | 0.76 | 0.001 |
| pg19-8k | base | 135.3 | 2599.6 | 2.13 | 1.82 | 0.155 |
| pg19-8k | new | 136.0 | 2588.9 | 2.03 | 1.82 | 0.152 |
| pg19-8k | fold | 144.5 | 2479.3 | 2.02 | 0.83 | 0.001 |

Values are means of each arm's two samples. Token arrays (8c845ed3 / 4b6b19b4 / 343ccf2b), rounds and acceptance are identical in all 18 samples, and `verify_argmax_chain_equal` is true. Plain decode: base 73.5 tok/s, new 74.05 (pg19-512 9969b648); base 73.7, new 74.2 (story-128 075581b5).

The plumbing alone saves about 0.1 ms of draft per round (+0.7%, near the 0.3% replicate spread). The batched fold takes about 0.86 ms off the teacher (+5.5% at 512, +4.3% at 2K, +6.3% at 8K). For reference, NInfer d44ab584's matched BF16 MTP4 at 512 tokens was 195.3 tok/s (w56).

057c682c1 also stops the teacher readback from draining the context. It's measured in w76.
