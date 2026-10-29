# Current pinned T5 GDN projection checkpoint

Status: operator PASS; paired model result negative; default legacy retained.

Pinned NInfer uses W4/T16/S7 sliced-K projection for T5 GDN input. The isolated
Rust candidate implements that schedule with 86016 dynamic shared bytes, two
token fragments, cg weight copies, ca padded-zero activation copies and the
existing FP8/BF16 arithmetic wrappers. Only T5 GDN QKV/Z shapes select it. The
legacy paired path explicitly declines those shapes, so both singles reach the
candidate. Other shapes and the absent selector retain the original path.

Parent read the complete device, selector, override, operator and registration
changes and the independent source review. Four selector tests, cross-Linux and
xtask Clippy, pinned Rust PTX generation, source-bound native tests and tools build
passed. Actual operator: all 24 cases passed the unchanged independent Higham
bound, finite/RNE/raw checks, poisoned output guards and bit-identical repeats.
Cases cover N48/6144/10240 and T1/2/3/5/8/9/15/16. Driver resources are 64 registers,
zero local bytes and zero static shared bytes; the actual function attribute and
launch both use 86016 dynamic bytes. Worst observed error/bound was 0.00223403.

Two alternating paired MTP4 model trials used the original 8192-input,
256-output budget, capacity 40960, FP8 and raw-v2 timing. Candidate/control request
wall ratios were 1.036711 and 1.036912. Average round-cost ratios were 1.031152
and 1.031334. Legacy used 89 rounds; candidate used 91. The report proves actual
candidate enqueues, but those host capture/enqueue counts are not graph-replay
counts. The extra rounds confound full-request attribution; the measured average
round cost is also higher.

Both candidate and legacy first diverge from the retained ordinary-target IDs
at output 100. Candidate and legacy diverge from one another at output 132 in
the first pair. This schedule therefore neither repairs the outstanding identity
failure nor demonstrates a performance improvement. Do not promote it.

The source/operator work remains useful as a qualified arithmetic experiment and
a negative technique comparison. Sanitizers, current-stack long NLL and complete
correctness are not established by its operator or short paired runs. No full
NInfer parity or superiority claim follows from matching its schedule.
