# Standalone canonical BF16 attention

The inactive per-query lift preserves the ordinary M1 v2 attention partition
separately for each query while retaining the session's frozen partial-slot stride.
By-value and device-position entries rebase Q and partial planes per query and
invoke the unchanged ordinary dispatch. The existing reduction merges all rows.
No model selector is installed by this standalone increment.

The retained hardware report passed all 43 shapes, both causal-poison variants,
and both position ABIs. Every active and neutral FP32 partial word, final BF16
output, and raw FP32 merge output matched separate ordinary M1 GPU launches.
The independent complete-dot FP64 oracle retained its existing component and
head-relative-L2 bounds. Parent checked every report comparison and failure count.
The raw report digest is
`ddfb4bc244b9f46ce85e5f7bd9895f98deba46cdf1b575dea9ecf86a7924d735`.

Both new entries reported 47 registers, zero local bytes, and 49,152 static
shared bytes. The ordinary multirow control reported different resources; that
does not prove a model performance gain. Timings remain synthetic single-shape
observations rather than final paired throughput evidence. Bounded sanitizer
and complete model receipts are tracked separately.

Pure geometry tests cover ordinary frozen-slot policy, split boundaries, caps,
and invalid extents. Comparison tests reject differing active/unused/final bits
and equally dirty unused records. The independent fixture tests exercise causal
future poisoning and exact uniform output. The isolated host snapshot passed
four geometry tests, Linux check, both Clippy gates, workspace formatting, and
Rust PTX compilation. Both ordinary v2 entry bodies are unchanged after compiler
block-label and local-depot symbol numbers, comments, and whitespace are
normalized. Their existing 416-byte local storage remains visible; it was not
removed or counted as a new improvement. The native isolated library suite
passed 1,706 tests with zero failures. Its fatal-child fixture is invoked by the
parent completion-failure tests. Native check, warning-denying Clippy, and the
supported tools build all exited zero. The isolated gate receipt binds these
commands and logs without claiming model integration or full safety parity.
