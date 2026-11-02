# Offline SASS memory-access inventory

Status: static evidence tooling only. No driver-image equivalence, launch
coverage, accepted address-space classification or native qualification follows.

`evidence/parity4-20261025/racecheck-validation/sass_shared_inventory.py`
joins supplied PTX entry names to supplied SASS text sections. It records each
function, instruction count, memory mnemonic, PC and predicate. Missing or
duplicate entries, malformed instructions, empty functions and truncated
sections fail. Unrecognized memory operations remain explicitly unresolved.

The historical shared-operation set is retained as a candidate set. Generic
`LD`, `ST`, `ATOM` and `UTMALDG` spellings do not become factual shared or global
classifications. Every output records `complete:false`,
`independently_reviewed:false` and `native_qualification:false`. Inputs and the
producer are hashed before and after parsing, and output must be fresh.

The parent ran the parser on the frozen 329-entry PTX/SASS pair and retained
329 text sections with 638 unresolved memory records in 34 entries. Of these,
334 `UTMALDG.2D` records occur in 31 entries. The remaining 304 generic records
occur in three entries, not 34. Together these groups account for the 34-entry
union; no per-PC source mapping is supplied.

Source/PTX inspection supports 168 shared-scratch candidates in
`row_logprob_topk_bf16` and 136 device-table/global candidates in the two GDN
folds. These observations do not change the parser's unresolved classifications.
The TMA records correlate with shared-CTA destination PTX instructions by entry
and count, which is also not an instruction-level mapping.

```text
PTX 11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a
SASS 6b188d0c309117aad8138d650ff551dd7c09fbeb5e28b61a5b4d458161b55876
inventory 016152fa9e9d4a7caf808f9882bb42b15204c71aae0e789cdffb4d26e6c7380a
```

Three neighboring CPU tests cover the actual section/local-function format,
predicates and PCs, unresolved TMA handling, malformed/truncated/duplicate
inputs and duplicate PTX entries. They establish parser behavior only.
Frozen offline SASS is not evidence that the driver loaded an identical image;
fresh native trace, tool-support and sanitizer-coverage evidence remain required.
