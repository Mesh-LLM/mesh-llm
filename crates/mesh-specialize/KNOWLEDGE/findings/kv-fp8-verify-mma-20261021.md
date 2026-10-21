# FP8-KV verify grouped MMA candidate

Default-off implementation, 2026-10-21. Arithmetic class CHANGED. No GPU,
SSH, ptxas, model execution, sanitizers, or NLL qualification ran in this lane.
Local compile receipts and PTX entry facts are recorded in the shared L2 report.

`MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=off|on` is process-fixed and defaults to off.
Empty, unknown, and non-Unicode values fail. On requires FP8 KV, direct KV
attention, split-decode attention, and the fine verify schedule. BF16 KV is an
error. Rows 2..=5 use the candidate, including zero past; other rows retain the
selected v1/v2 kernel. Eager and device-position entries have the existing fine
FP8 argument order, including both scale pointers.

`kernels/nvptx/attention_split_fp8_mma.rs` independently decodes E4M3FN codes
times FP16 row scales with explicit FP32 multiply and BF16 RNE. It writes the
same XOR-swizzled BF16 shared tiles as the existing BF16 MMA kernel. Its private
QK, online-softmax, PV hi+lo, geometry, and record-writing helpers are duplicated
from `attention_split_mma.rs` because those helpers are not public. Existing
public codec and instruction helpers are reused. The BF16 kernel is unchanged.

Fine FP8 partitioning is preserved exactly: active=min(ceil(total/16),slots),
begin/end=floor(tiles*split/active)*16. Within a partition, MMA processes up to
32 keys per iteration. Staging zero-fills past the partition end, and score
masking clamps each row's causal bound to that end. This prevents both reading
the next partition and counting its padded zeros in softmax. K is double buffered,
V single buffered, 49,152 bytes static shared, four warps, no dynamic shared.
The unchanged reducer consumes the 258-float partial records.

The direct FP8 runtime report exposes `kv_fp8_verify_mma.selected` and
`kv_fp8_verify_mma.dispatch_count`. Counts include eager enqueues and graph
captures, not graph replays. The candidate has precedence over FP8 v2 for rows
2..=5 and doesn't increment v2's counter when MMA actually launches.

`xtask specialize kv-fp8-verify-mma-check` compares the v1 control and both
MMA entries against independent host codec decoding followed by the complete
logical FP64 attention oracle. It retains all 14 existing BF16 MMA cases,
including rows 2..5, past 0, tails 27/28/31/32, wide magnitudes and spare
capacity. Input readback covers codes and scales; guarded outputs cover partial,
BF16 and FP32 planes. A rows=6 no-write check covers device rejection. AB/BA
CUDA events time partial-plus-reduce at 8192 and 32767 keys, never model throughput.

Expected gain is lower verify attention time from tensor-core QK/PV and a
32-key online-softmax step instead of serial-key updates. FP8 decoding adds
synchronous shared stores, so the BF16 candidate's measured 0.66x operator time
is not a prediction for this candidate. No speedup is claimed.

Before promotion, run the operator check on SM120, unfiltered eager/graph
memcheck/synccheck/racecheck, verify-mode teacher-forced NLL with FP8 KV in both
arms, MTP state/acceptance checks, and seven alternating paired model runs at
8K/32K with capacity 40960. Decode-mode scoring alone does not exercise this
kernel. Apply the continuation ledger's quality budgets and require nonzero
dispatch counts. Keep default off until these gates are complete.
