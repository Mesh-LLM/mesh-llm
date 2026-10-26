# Canonical selected edge qualification

The selected 28-row canonical EOS/failure batch finished with 26 passing rows
and two unmet BF16 midround EOS scenarios. All twenty failure-cleanup rows
passed across BF16/FP8 and eager/graph execution. Parent checked actual site,
stream drain, zero live readers, released ownership, inaccessible stale hidden
exports, and a successful next request for both Run and Skip at every site.

Six EOS rows passed: first-output stops in all four partitions, and genuine
midround stops in both FP8 partitions. The FP8 midround cases retained
`[22767,248046]` and discarded four unpublished outputs. Both BF16 midround
fixtures instead stopped at the first output; they remain failed. The strict
scenario gate was not relaxed, and a real replacement-fixture discovery is queued.

The launcher kept its complete 406-row inventory and correctly returned exit 1.
`evidence_and_inventory_valid` is true, while full qualification remains false.
The selected summary binds every row digest and the original qualification
report. It cannot replace unrun operators, quality, sanitizer rows, or performance
evidence. Before/after service and container preservation checks also passed.
All 28 selected raw-report SHA-256 bindings were rechecked on Carrack and passed.
