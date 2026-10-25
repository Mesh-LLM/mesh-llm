# Raw-token model identity

The native model benchmark now hashes its embedded `tokenizer.json` resource
through the retained source descriptor. Its `raw_token_identity` report records
that digest and the row-ordered proposal domain as SHA-256 of little-endian u32
target IDs. Ordinary decoding uses the full 248,320-token domain. Native MTP
uses the actual checked 131,072-row map selected by the loaded artifact.

These reads happen outside every request timer. The benchmark does not reopen
the model path, invent a tokenizer digest from a manifest, or infer proposal
mapping from vocabulary size. Failed resource reads poison the source. Mspec
benchmark behavior is unchanged.

The xtask report also hashes its running executable with a bounded 64 KiB
buffer after request execution, outside request timers. The receipt producer can
therefore compare actual executable, PTX, model, tokenizer, and proposal-domain
digests against the frozen manifest rather than copying its labels unchecked.

`xtask specialize parity-import-ours --manifest FILE --raw-report FILE --launch
FILE --output NEW_DIRECTORY` converts one warmup and one measured request. The
launch record binds the raw file SHA-256, actual process exit, cell, pair, and
observed serial position. The importer checks actual model/tokenizer/head and
executable/PTX/device identity, full output counts, cursors, stop policy, graph
selectors, allocation reuse, raw timing, and cache/sampling exclusion before
writing the two collector-compatible receipts. A wrong alternating position
fails rather than being corrected from the pair number.

Decode throughput uses the retained-output count minus one divided by the
observed first-to-last accepted-output wall interval. Full request latency uses
public entry to typed result return. Target prefill remains engine-local phase
attribution. No allocator payload peak is relabeled as actual device high-water;
missing independently measured peak memory keeps the final gate incomplete.

Admission distinguishes the configured 2048-row chunk ceiling from the
workspace's active row extent, which is 106 for a 106-token prompt. It requires
both observed values, so a valid short prompt is admitted without accepting a
changed configured chunk size. Warmup must explicitly report the actual
prepared prompt IDs; a missing vector cannot inherit the manifest's vector.
Both fixes have rejecting regressions. All 32 current parity-contract tests,
xtask check, and warning-denying Clippy pass locally and on Carrack.

The resource/hash tests pass locally and on Carrack. All 29 parity-contract
tests, including the actual file importer/collector round trip, pass on both
hosts. Warning-denying Clippy and checks pass for mesh-specialize and xtask.
The native immutable release tool build passed. Four actual emitted-report
checks, BF16/FP8 ordinary/MTP4, are queued under the existing serial GPU lock.
Live emitted-report qualification remains pending.
The Linux cross-check on the workstation could not run because its C compiler
`x86_64-linux-gnu-gcc` is absent. Native validation uses the owned Carrack root.
The matched raw-token reference adapter and 35-cell performance matrix remain
open. No NInfer tokenization equivalence or performance parity is claimed.

The required `just no-console-print` check still fails on the same three
archived `println!` calls in
`selected-recurrence-reference-20261017/originals/main.rs`, lines 78, 266, and
284. None is part of this increment. `git diff --check` passes.
