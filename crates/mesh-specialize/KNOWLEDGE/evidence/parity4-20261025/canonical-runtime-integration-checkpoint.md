# Default-off canonical target integration checkpoint

This increment wires the already committed ordinary-arithmetic row operators
into explicit target verification forwards with two through five active rows.
Prompt forwards, singleton decode, and ordinary graph decode do not select it.
The parent selector and both optional shared NVFP4 selectors remain off by
default. Selection validates the required ordinary decode policies before
resolving the corresponding functions.

The integration extends the raw GDN projection lifetime through convolution,
uses canonical per-query attention for each KV format, and records successful
projection/MLP dispatches separately from shared-operator dispatches. These
counters measure eager launches and graph captures, not graph replay execution.

Canonical GDN convolution record publication now lives in
`stream_forward/gdn_record/canonical.rs`. Its kernel, arguments, grid, block,
record pointers, and fused-record mode are unchanged from the exercised branch.
The isolated increment falls back directly to the existing rounded v2 record
path; the separate negative FP32-window experiment is not included.

The first ownership extraction increased the existing GDN forward's cognitive
complexity to 21 against a limit of 20. Role dispatch was moved into the owning
record module, without a lint suppression. The corrected working tree passed
46 focused canonical tests, Linux check, engine warning-denying Clippy, and
runner warning-denying Clippy. The isolated snapshot independently passed Linux
check and warning-denying Clippy. The staged fallback needed the formatter's
multiline call layout; that formatting check subsequently passed. Native gates
passed 1,717 tests, check, warning-denying Clippy, and the supported tools build.
`canonical-runtime-isolated-gates.json` binds the logs and isolated binary/PTX.
Real-model validation of that isolated bundle is queued; the integration is not
yet committed or promoted.

Cargo emitted the same multiset of 168 workspace-manifest warning lines as the
prior isolated FP8 attention tools build; manifest traversal order differed.
These concern existing workspace metadata, not new Rust compiler diagnostics.
The required `just no-console-print` check failed only on the three retained
archived `println!` calls at lines 78, 266, and 284 in
`selected-recurrence-reference-20261017/originals/main.rs`. Those files remain
unchanged. The new canonical record module has no language-server diagnostics.

Previously retained complete boundary partitions and individual shared-operator
proofs describe their own exact source/tool/PTX snapshots. They are not evidence
that the newly isolated snapshot has executed on hardware. This checkpoint does
not promote the selector, relax ordinary/speculative token identity, resolve the
BF16 midround-EOS fixture, or establish complete performance or technique parity.
