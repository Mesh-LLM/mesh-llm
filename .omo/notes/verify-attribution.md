# MTP4 decode attribution, 2026-10-29

The existing NInfer traces cannot provide named kernels inside the verify
graph. They contain graph envelopes, not graph-node activity. The two eager
decode kernels are attributable, and the graph envelopes account for nearly
all of the remaining round duration. A node-level recapture of **NInfer as
well as ours** is required to assign the 4-9% gap to projection, attention,
GDN, or other kernels. No GPU commands were executed for this analysis.

## Evidence and measured window

Read-only inputs on Carrack:

`/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029/{bf16,fp8}.{sqlite,json}`

The capture recipe is
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/ninsys.sh`.
It used `nsys profile -t cuda,nvtx`, with no `--cuda-graph-trace=node`.
The databases contain `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` but no
`CUDA_GRAPH_NODE_EVENTS`. All 14,416 BF16 and 14,516 FP8 kernel rows have
NULL `graphId` and `graphNodeId`. Exporting the `.nsys-rep` again cannot
recover kernel activity the capture did not record.

The analyzer selects the last of two `generate` ranges, corresponding to
one warmup and one measured repetition. It resolves registered NVTX strings
with `coalesce(NVTX_EVENTS.text, StringIds.value)`. GPU kernel names come
from `CUPTI_ACTIVITY_KIND_KERNEL.demangledName` joined to `StringIds.id`,
with `shortName` joined separately for boundary and count checks.

The start is the end of the final initial-token
`sampling_group_finalize_sample_kernel`, after the measured request's target
and MTP prefill and before its first draft graph. This excludes prefill and
initial-token selection while including the draft graph that precedes the
first verify-input kernel. Starting at `prepare_verify_inputs_kernel` would
incorrectly drop the first round's draft work. The end is the measured
`generate` range's end. Only GPU intervals fully contained in these bounds
are counted; host NVTX durations never substitute for GPU kernel durations.

| Field | BF16 KV | FP8 KV |
|---|---:|---:|
| Decode start, Nsight ns | 8250665022 | 7441677638 |
| Decode end, Nsight ns | 9747657495 | 8787202126 |
| Verify-input kernel count | 90 | 82 |
| Adapter speculative rounds | 90 | 82 |
| Adapter engine decode rounds | 90 | 82 |
| Accepted / drafted tokens | 165 / 354 | 173 / 325 |
| Eager decode kernel rows | 180 | 164 |
| Graph-node decode kernel rows | 0 | 0 |
| Total visible decode kernel time, ms | 15.088636 | 13.819128 |
| Adapter decode wall time, ms | 1494.961972 | 1343.361746 |

## Per-round family table

All numbers are ms/round. `Unavailable` means missing graph-node evidence,
**not zero cost**. The GDN entry is the eager recurrent fold only, not the
recurrence kernels inside verify.

| Kernel family | BF16 KV | FP8 KV |
|---|---:|---:|
| NVFP4 SwiGLU | Unavailable | Unavailable |
| NVFP4 down | Unavailable | Unavailable |
| NVFP4 projection / unresolved role | Unavailable | Unavailable |
| FP8 projections | Unavailable | Unavailable |
| Attention / KV | Unavailable | Unavailable |
| GDN recurrence, visible fold only | 0.166276 | 0.167128 |
| GDN convolution | Unavailable | Unavailable |
| GDN control | Unavailable | Unavailable |
| Norms | Unavailable | Unavailable |
| Quantize | Unavailable | Unavailable |
| Head / LM | Unavailable | Unavailable |
| MTP draft-specific entries | Unavailable | Unavailable |
| Sampling | Unavailable | Unavailable |
| Verify input preparation | 0.001376 | 0.001398 |
| Visible kernel sum and interval union | 0.167652 | 0.168526 |
| Kernel plus graph-envelope interval union | 16.544052 | 16.308140 |
| Profiled adapter wall | 16.610689 | 16.382460 |
| Wall minus envelope union, lower bound | 0.066636 | 0.074320 |
| True kernel-busy time / launch-idle gap | Unavailable | Unavailable |

Exact visible names:

- `ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<FoldGeometry<48,16,48,10240>, GdnReplayFoldKernelRows>`:
  90 / 82 calls, 14.964796 / 13.704504 total ms.
- `ninfer::ops::<unnamed>::prepare_verify_inputs_kernel`:
  90 / 82 calls, 0.123840 / 0.114624 total ms.

`VERIFY_DETAILS=1` prints the full demangled template signatures.

## Graph-level ledger

These are GPU graph **envelopes**, not named-kernel execution totals.
Graph IDs are local to these captures. The observed sequence is graph 847,
verify-input preparation, graph 796, graph 860, eager recurrent fold, then
one optional graph from 863/866/869/872. Graph 796 is the verify candidate
and 847 the draft candidate based on ordering and duration. Those role labels
are inference, not kernel or NVTX attribution.

| Graph ID | BF16 launches | BF16 ms/round | FP8 launches | FP8 ms/round |
|---|---:|---:|---:|---:|
| 796 | 90 | 14.058620 | 82 | 13.864388 |
| 847 | 90 | 2.247228 | 82 | 2.200904 |
| 860 | 90 | 0.013455 | 82 | 0.013703 |
| 863 | 21 | 0.016840 | 14 | 0.012395 |
| 866 | 20 | 0.016329 | 21 | 0.019040 |
| 869 | 12 | 0.009911 | 11 | 0.010064 |
| 872 | 17 | 0.014018 | 21 | 0.019120 |

The graph-plus-kernel union closely matches the supplied 16.54 / 16.30
reference. The actual profiled adapter wall is 16.610689 / 16.382460.
Use the latter when subtracting time from this capture. Graph envelopes can
contain internal idle intervals, so subtracting their union from wall gives
only a lower bound on launch/idle overhead. Subtracting visible kernel time
alone would mislabel approximately 16 ms/round of missing graph activity as
idle. Never sum overlapping streams to report GPU-busy time; the analyzer
unions intervals and reports summed kernel durations separately.

## Scripts and reproduction

The shared analyzer is `.omo/notes/verify-attribution.py`. It uses Python's
standard library and opens SQLite in `mode=ro`. A CPU-only validated copy is
also at
`/data/parity4-evidence-20261025/helper-verify-attribution-20261029/verify-attribution.py`.

```bash
R=/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029
VERIFY_DETAILS=1 python3 verify-attribution.py \
  ninfer-bf16="$R/bf16.sqlite" ninfer-fp8="$R/fp8.sqlite"
```

`.omo/notes/ours-nsys-verify.sh` is parent-only. It takes the GPU lock before
any other work, creates a unique new evidence directory, clears inherited
experimental selectors, and uses the requested `head-bundle-a5e57a21db`
xtask/PTX. It runs both KV types with the 8192-token comma-list prompt,
256 outputs, MTP4, one repetition, raw-ids-v2, default target, and auto
decode/verify graphs. The benchmark supplies its existing single explicit
warmup of six outputs. Crucially, the capture adds
`--cuda-graph-trace=node`. NInfer must also be recaptured with that flag;
keep the original evidence intact.

The current our-engine bundle has no NVTX phase markers. The analyzer
deliberately refuses to guess its decode window from a host duration or an
unrelated Instant clock. After capture, inspect the ordered kernel timeline:

```bash
python3 verify-attribution.py --timeline ours-bf16=/NEW/bf16.sqlite
```

Audit the **measured** target and draft prefill completion, not warmup or
target-prefill alone, and supply the resulting Nsight GPU bounds:

```bash
export VERIFY_WINDOWS='{"ours-bf16":[START_NS,END_NS],"ours-fp8":[START_NS,END_NS]}'
python3 verify-attribution.py \
  ninfer-bf16="$R/bf16.sqlite" ours-bf16=/NEW/bf16.sqlite \
  ninfer-fp8="$R/fp8.sqlite" ours-fp8=/NEW/fp8.sqlite
```

The analyzer then applies identical GPU timestamp containment and family
rules to either engine and prints columns side by side. Automatic our-engine
window selection remains unavailable without a phase marker or an audited
trace. This is an explicit limitation, not a tested capture-analysis result.

Family grouping uses full template names: NVFP4 `SwiGlu` epilogues and
residual-add epilogues separate SwiGLU and down; Rust PTX names such as
`nvfp4_swiglu_*`, `nvfp4_verify_down_add*`, `fp8_a16_small_t_w16s1`,
`kv_fp8_*`, and `gdn_*` map to the same categories. Projection entries whose
role is not encoded in the symbol stay unresolved rather than guessed.
Shared kernels used by both draft and target stay in their arithmetic
family; `mtp draft-specific` does not claim to measure the entire draft
phase. Separating verify-only costs from draft/teacher shared kernels needs
phase/graph membership in a node trace, not names alone.

## Validation and remaining blocker

The analyzer ran successfully on both original NInfer SQLite databases and
cross-checked both round counters against the verify-input kernel count.
Python byte compilation and `bash -n .omo/notes/ours-nsys-verify.sh` passed.
Python LSP reported no errors. Bash LSP was unavailable because
`bash-language-server` is not installed; shell syntax was checked directly.
No Cargo build, GPU capture, lock acquisition, or git/index operation ran.

The requested full named-kernel table and true kernel-busy/idle split cannot
be computed from these captures. The missing data is graph-node activity,
not a SQL join or windowing issue. The parent needs node-level NInfer and
our-engine captures before the remaining gap can be assigned to kernels.
