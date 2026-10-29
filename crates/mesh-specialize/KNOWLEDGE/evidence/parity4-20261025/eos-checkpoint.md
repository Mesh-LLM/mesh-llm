# Actual EOS boundary proof

The source-bound default-stack EOS check completed successfully on Carrack GPU0.
It drives the same ordinary and speculative loops with explicit Qwen EOS IDs
248044 and 248046, under both Run and Skip policies. All three case receipts
passed exact active state/hidden/logit and retained-output comparison.

| Prompt rows and placement | Retained IDs | Discarded after stop | Actual target frontier |
| --- | --- | --- | --- |
| 2047 fresh | `[248046]` | 0 | 2047 |
| 2049 fresh | `[22767,248046]` | 4 | 2054 |
| 2048 retained/fused | `[248046]` | 0 | 2048 |

The first and third cases stop at the prefill token with no decode round. The
second retains EOS within a real speculative round and accounts for four already
consumed but unpublished outputs; it does not fabricate a rewind to the retained
ID count. Ordinary and speculative retained IDs match. Actual cursors and final
active states were observed before retention. The validator rejects continued
output after EOS, missing stop evidence, wrong discarded counts and extra rounds.

Parent read all three actual reports. `EOS_HARDWARE_EXIT=0` confirms command
completion. This is bounded FP8/graph-auto evidence for these placements, not the
complete BF16/eager/interleaving or boundary matrix. Fixed-output benchmark calls
continue to use an empty stop set and cannot silently terminate early.
