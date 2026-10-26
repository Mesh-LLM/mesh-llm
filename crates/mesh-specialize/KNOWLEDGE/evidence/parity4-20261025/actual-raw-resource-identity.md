# Actual raw resource identity

Four completed ordinary/MTP4 and BF16/FP8 requests used the actual embedded
tokenizer and proposal-head objects. Each consumed 106 raw prompt IDs, retained
16 output IDs, and ended at cursor121 with capacity40960. Reports contain the
running executable/PTX hashes and raw call-return timing contract. The saved
`actual-raw-resource-identity.json` binds every raw report checksum.

Both KV formats report the same tokenizer digest. Ordinary requests report a
248,320-row full head; MTP4 requests report the same 131,072-row optimized head
domain. These are hashes of actual row-ordered target IDs, not labels inferred
from requested flags. The completed BF16 ordinary cell was reused after the
accidental reboot only after checking its build, KV, prompt, and timing identity.
The remaining three cells completed in the recovery run.

This proves our resource receipt path only. Cross-engine tokenizer/input-ID
identity, matched NInfer head selection, the final 35-cell matrix, peak memory,
and named-kernel attribution remain unqualified. Reader/owner completion clocks
are null in this older immutable MTP bundle and are not inferred from return
time. Request durations here are observations, not paired performance results.
