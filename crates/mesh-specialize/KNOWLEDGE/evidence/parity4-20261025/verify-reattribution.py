#!/usr/bin/env python3
"""CPU-only whole-round attribution of four existing Nsight SQLite captures.

Usage: python3 .omo/notes/verify-reattribution.py /tmp/verify-reattribution
Root layout: {ours,ninfer}/{bf16,fp8}.{sqlite,json}. Print Markdown to stdout.
Reuses verify-attribution.py's immutable reader, counter checks, and union.
No CUDA imports, GPU commands, or writes to the evidence databases.
"""
from __future__ import annotations

import json
import os
import runpy
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Final

BASE_PATH: Final = Path(__file__).resolve().parents[2] / "crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/verify-attribution.py"
BASE: Final = runpy.run_path(str(BASE_PATH))
OUR_WINDOWS: Final = {"ours-bf16": [74998054677, 76773584655],
                      "ours-fp8": [62892669629, 64417107500]}
ROLES: Final = (
    "Target embedding / entry norm", "GDN norm + A/B projection + control",
    "GDN quantize", "GDN QKV/Z projections", "GDN convolution",
    "GDN QK prepare", "GDN recurrence", "GDN output gating/norm",
    "GDN output projection/residual", "Attention input norm", "Attention quantize",
    "Attention QKV projections", "Attention QK norm / RoPE / KV write",
    "Attention partial / fused append", "Attention merge", "Attention output gate",
    "Attention output projection/residual", "MLP norm", "MLP quantize",
    "MLP NVFP4 gate/up/SwiGLU", "MLP NVFP4 down/residual",
    "MLP FP8 gate/up/SwiGLU", "MLP FP8 down/residual", "Target final norm",
    "Target LM head", "Target sampling / accept", "GDN accepted-state fold",
    "MTP projections FC", "MTP projections QKV / teacher KV",
    "MTP projections output", "MTP projections gate/up", "MTP projections down",
    "MTP attention partial", "MTP attention merge", "MTP attention preparation/gate",
    "MTP proposal head", "MTP sampling / remap", "MTP norms / residual / SwiGLU",
    "MTP embedding / concat / split", "Verify input / proposal control", "UNMAPPED",
)
METHOD: Final = """## Method and boundary

CPU-only analysis on 2026-10-30. Inputs are immutable copies from Carrack,
under `/data/parity4-evidence-20261025/ours-nsys-verify-mtp4-8192-20261029-DxJYXx/`
and `/data/parity4-evidence-20261025/ninfer-nsys-node-mtp4-8192-20261029/`.
Each supplies `bf16.sqlite`, `fp8.sqlite`, and adjacent benchmark JSON.
The earlier `ninfer-nsys-mtp4-8192-20261029/` captures have opaque graph
envelopes rather than complete node kernels. They cannot support this ledger.

Reproduce with Python 3.10 or newer:

```sh
python3 .omo/notes/verify-reattribution.py /tmp/verify-reattribution
```

The root has `{ours,ninfer}/{bf16,fp8}.{sqlite,json}`. The script reuses
`verify-attribution.py`'s read-only reader, request selection, counter checks,
and interval union, replacing its family mapper and contaminated our-side bounds.
All selected kernels satisfy start >= lower bound and end <= upper bound.
No graph envelope is added to kernel time. Exact signatures and launch grids
below make each role assignment auditable; duplicate names are disambiguated
by graph membership, layer enqueue order, matrix geometry, and fused epilogue.

Both engines use the same logical cycle: recursive MTP proposals, target verify,
target LM head and selection/acceptance, accepted-state recovery, and teacher
cache update, ending ready for the next recursive proposal. Initial target and
MTP prompt prefill and the initial seed proposal are excluded. Our lower bounds
are the final `greedy_bf16_finish` after the two-row MTP seed forward. NInfer's
lower bounds are the last initial `sampling_group_finalize` before the first
`prepare_verify_inputs` in the last measured generate request. End at our final
teacher proposal/sample or NInfer's measured generate end. All reported target
rounds remain: 98/90 BF16 and 89/82 FP8. Every round contains 48 GDN and 16
attention layers. Our tail verifies two BF16 rows or four FP8 rows; NInfer
replays five-row verify graphs, so these are matched operator windows, not an
identical token trajectory or identical total row-work experiment.

The draft/teacher cycle is rotated across implementations. Ours executes
full multirow teacher blocks, including the next seed proposal; NInfer uses
FC plus K/V-only teacher cache updates and four proposal forwards per round.
Thus executed Q4 counts are 388/360 BF16 and 355/328 FP8, distinct from report
drafted counts. This is intentional retained work, not permission to compare
all draft time as equal-work microbenchmarks. Final unused proposals are not
silently deleted. Source ownership comes from our
`src/kernels/cuda/stream_forward/{layers.rs,gdn_fusion.rs,verify_schedule/fp8_pair.rs}`
under `crates/mesh-specialize/`, plus NInfer pin
`2c94555b8a74c3feff25df8a50b767c22961e559`,
`src/models/qwen3_5/execution/{gdn,attention,dense_mlp,mtp}.cpp`.
The two corrected helper notes are `.omo/notes/mtpdec.md` and
`.omo/notes/fp8vattn.md`.

Fusion accounting is explicit. GDN norm, A/B projections, and control are one
indivisible row. GDN QKV and Z are one row. Our separate QK prepare has no
standalone NInfer kernel because NInfer folds that work into projected conv.
No chunked prepare appears in decode. Attention QK norm/RoPE/KV write stays
bundled because our prepare fuses normalization and RoPE, while NInfer fuses
cache append into attention partial. MLP gate/up/SwiGLU stays bundled. NInfer
quantization is separate; ours reads A16 in the NVFP4 gate kernel. Output
residual fusion differs, so MLP norm cannot be interpreted without output
projection/residual rows. Zero rows explicitly indicate fused or absent
standalone launches, not missing kernels.

Kernel SUM is additive device execution time; UNION removes overlap. Window
span minus UNION is a non-kernel residual, not automatically CPU launch cost.
Copies/memsets are measured separately and included in the all-activity union.
The remaining residual includes launch/host scheduling/synchronization and
unobserved boundary overhead; no CPU-cause partition is claimed. Report decode
wall has a different host timer scope, so its difference from GPU-window span
is retained, not forced to zero. Missing activity tables mean no recorded events.

## Findings and actionable ranking

Positive delta means ours is slower. These are one profiled run per engine and
KV mode, not repeated speedup estimates. Full role ranking follows each table.

### BF16 top five investigation targets

1. Target attention partial plus merge: +0.760067 ms/round. Ours
   `attention_split_fine_bf16_v2_position` and `attention_split_reduce_bf16`;
   NInfer `bf16_kv_grouped_mma_kernel` with five-row
   `Bf16KvGroupedMmaSchedule<32,32,1,2,0>` and `bf16_kv_merge_kernel`.
   Partial +0.550410, merge +0.209657. This is the largest real arithmetic
   scheduling gap. Include the adjacent prepare/append and gate rows when
   evaluating a fused replacement, since append ownership differs.
2. MTP norms/residual/SwiGLU: +0.213683. Ours `embedding_norm_bf16`,
   `residual_norm_bf16`, `residual_add_bf16`, `native_mtp_silu_mul_paired`;
   NInfer `rmsnorm_cta_bf16x2_kernel`, `residual_add_bf16x8_kernel`,
   `silu_mul_kernel`. Aggregate mean is 9.160 versus 1.437 us/call despite
   fewer calls on our side. This is a real latency target, with full teacher
   forward versus K/V-only teacher work as a count/row confounder.
3. MTP attention partial plus merge: +0.166010. Ours
   `attention_split_decode_bf16` / `attention_split_fine_bf16_v2` and
   `attention_split_reduce_bf16`; NInfer `bf16_kv_grouped_mma_kernel` with
   `Bf16KvGroupedMmaSchedule<16,32,2,2,1>` and `bf16_kv_merge_kernel`.
   Partial means 54.718 versus 25.969 us/call; merge 18.912 versus 5.407.
   Real per-call gap, but our multirow teacher attention is extra work.
4. GDN recurrence: +0.050421. Ours `gdn_recurrent_ninfer_record_v2`;
   NInfer `gated_delta_net::recurrent_record_kernel<true>`.
   Both have 48 calls/round; mean 8.220 versus 7.170 us/call. Investigate
   the execution/record schedule, not a missing separate prepare family.
5. GDN QKV/Z projection: +0.048573. Ours
   `fp8_a16_small_t_w16s1_pair`, with tail `fp8_a16_simt_r2v16s_t2`;
   NInfer `fp8_a16_sliced_k_mma_kernel`, segmented output `<10240,6144>`.
   Means 52.727 versus 52.792 us/call show most aggregate difference is
   our tail's split projection launches, not slower dominant pair calls.
   Action is tail-shape dispatch/packing; do not predict a 0.049 ms steady
   five-row speedup from this number.

### FP8 top five investigation targets

1. MTP norms/residual/SwiGLU: +0.212735, same exact entries as BF16.
   Mean 9.082 versus 1.449 us/call. Teacher row-work caveat still applies.
2. MTP attention partial plus merge: +0.080207. Ours
   `fp8_kv_grouped_mma_decode` / `fp8_kv_grouped_mma_kernel` and
   `attention_split_reduce_bf16`; NInfer `fp8_kv_grouped_mma_kernel`
   with `Fp8KvGroupedMmaSchedule<1,8,32,2,true>` and
   `causal_natural_merge_kernel` on one-row draft grids. Partial means
   24.826 versus 14.720 us/call; merge 15.447 versus 5.389. Real per-call
   difference, partially unequal teacher work.
3. Matched MTP Q8 projections plus Q4 proposal head: +0.057826.
   Ours `native_mtp_q8_sliced_k_fc_c4/c8`,
   `native_mtp_q8_projection_{qkv,attention_out,mlp_cat,mlp_down}_c4/c8`,
   `native_mtp_q4_head_gemv`; NInfer `q8_a16_sliced_k_mma_kernel`
   at K10240/K5120/K6144/K17408, teacher `q8_a16_simt_kernel`, and
   `q4_a16_gemv_kernel`. Full exact names/grids are in the inventory.
   Q8 contributes +0.049584, proposal head +0.008243. Investigate live
   activation-column staging in QKV/down; FC is faster on our side.
   This is a modest mixed count/latency target, not the old 0.67 ms gap.
4. GDN QKV/Z: +0.046945. Ours pair plus four-row tail
   `fp8_a16_simt_r2v16s_t4`; NInfer segmented FP8 kernel as above.
   Means 53.270 versus 52.890 us/call; tail count inflation remains.
5. GDN recurrence: +0.037634, same exact entries as BF16.
   Mean 7.984 versus 7.200 us/call at 48 calls/round.

Target FP8 partial plus merge is +0.035136, just below those five targets:
0.432903 versus 0.397767 ms/round. Ours
`fp8_kv_verify_v2_kernel_position` / `fp8_kv_verify_v2_merge`;
NInfer `fp8_kv_grouped_mma_kernel` with
`Fp8KvGroupedMmaSchedule<5,8,64,1,true>` / `causal_natural_merge_kernel`.
Our merge is already faster, offsetting the partial gap. Argument type
`QuantizedCausalCacheView` does not make attention a quantization kernel.

### Bookkeeping corrections and candidate context

BF16 matched MTP Q8 plus Q4 is 2.064307 versus 2.024685 ms/round,
delta +0.039622. The former 1.52 versus 0.85 comparison mixed projection,
head, and prefill scopes. The old our window included four large prompt FC
launches and eight K/V projections, and the initial two-row proposal forward.
FP8 had the same boundary defect. Those kernels are absent here.

MLP norm's +0.071810 BF16 / +0.070826 FP8 is not an independent actionable
gap: our residual add belongs there while NInfer fuses it into output
projections. Combining MLP norm and GDN/attention output projections gives
-0.041262 / -0.040694. Similarly NVFP4 gate/up alone is +0.065622 /
+0.068154, but including its separate NInfer quantization gives -0.032555 /
-0.029911. Our GDN QK prepare + conv is 0.116200 versus 0.131953 BF16 and
0.119208 versus 0.132407 FP8. A standalone +QK prepare row is fusion
bookkeeping, not a missing 0.05 ms optimization opportunity.

The pending BF16 vattn candidate measured -0.77 ms/round wall, supplied by
the task, not measured again here. The baseline target partial+merge delta
of +0.760067 makes that result plausible and correctly locates its scope.
Do not subtract GPU SUM from wall as a proof or transplant the benefit to
FP8. After that candidate, BF16 draft norms/attention, residual host gaps,
and smaller projection/recurrence effects remain. The candidate does not
resolve FP8's whole-round gap.

Complete node captures have different profiled host walls from the earlier
graph-envelope captures: NInfer 16.768562 BF16 and 16.539885 FP8 ms/round,
not the earlier 16.54/16.31 quoted host comparison. Our corrected-window
kernel SUM is 17.826558/16.767466; NInfer 16.555540/16.324117. SUM deltas are
1.271018/0.443349. Window span deltas are 1.326688/0.562344. Host-report
wall deltas are 1.349050/0.588594. These are three different clocks/scopes.
The original 18.09/17.07 our kernel-family totals contained prompt work.
No current gap is assigned wholesale to draft projections or FP8 attention.

kb: none. This analysis changes no runtime or kernel; this report is its
evidence artifact. No GPU, index operation, or commit was used.

"""


@dataclass(frozen=True, slots=True)
class Kernel:
    start: int
    end: int
    name: str
    short: str
    x: int
    y: int
    z: int
    graph: int | None


@dataclass(frozen=True, slots=True)
class Attribution:
    engine: str
    kv: str
    rounds: int
    start: int
    end: int
    wall: float
    kernels: tuple[tuple[Kernel, str], ...]
    copies: tuple[tuple[int, int], ...]
    memsets: tuple[tuple[int, int], ...]
    accepted: int
    drafted: int


def draft_role(k: Kernel) -> str:
    """Classify entries, never substrings of argument types such as QuantizedCache."""
    n = k.name.lower()
    entry = n.replace("<unnamed>", "anonymous").split("<", 1)[0]
    if "prepare_verify" in entry or "proposal_token" in entry:
        return "Verify input / proposal control"
    if "fold" in entry:
        return "GDN accepted-state fold"
    if "q8" in entry:
        if "fc_" in entry or "(int)10240" in n:
            return "MTP projections FC"
        if "qkv" in entry or "q8_a16_simt" in entry or k.x == 896:
            return "MTP projections QKV / teacher KV"
        if "atten" in entry or "(int)6144" in n:
            return "MTP projections output"
        if "mlp_c" in entry or k.x == 2176:
            return "MTP projections gate/up"
        if "mlp_d" in entry or "(int)17408" in n:
            return "MTP projections down"
    if "q4" in entry:
        return "MTP proposal head"
    if any(s in entry for s in ("greedy", "argmax", "remap_ids")):
        return "MTP sampling / remap"
    if "merge" in entry or "split_reduce" in entry:
        return "MTP attention merge"
    if any(s in entry for s in ("grouped_mma", "attention_split")):
        return "MTP attention partial"
    if any(s in entry for s in ("attention_qk", "kv_append", "::kv::write", "rope_fixed", "sigmoid_mul", "attention_gate", "rmsnorm_warp")):
        return "MTP attention preparation/gate"
    if any(s in entry for s in ("norm", "residual_add", "silu_mul")):
        return "MTP norms / residual / SwiGLU"
    if any(s in entry for s in ("embed", "concat", "split_bf16", "gather_columns")):
        return "MTP embedding / concat / split"
    return "UNMAPPED"


def target_roles(kernels: list[Kernel], target_graphs: set[int]) -> tuple[tuple[Kernel, str], ...]:
    """Track target layer ownership in execution order, including identical entry names.

    Target graphs are identified by their vocabulary head, not graph-ID constants.
    Section changes follow source enqueue order. Fused entries remain indivisible.
    """
    output: list[tuple[Kernel, str]] = []
    layer = "GDN"
    section = "input"
    for i, k in enumerate(kernels):
        n = k.name.lower()
        entry = n.replace("<unnamed>", "anonymous").split("<", 1)[0]
        nxt = kernels[i + 1] if i + 1 < len(kernels) else k
        if k.graph not in target_graphs:
            output.append((k, draft_role(k)))
            continue
        role = "UNMAPPED"
        if "embed" in entry and "norm" not in entry:
            layer, section = "GDN", "entry"
            role = "Target embedding / entry norm"
        elif "gdn_norm_gating" in entry or "gdn_control::norm_simt" in n:
            layer, section = "GDN", "input"
            role = "GDN norm + A/B projection + control"
        elif "head_mma" in entry or k.x == 15520:
            section = "head"
            role = "Target LM head"
        elif any(s in entry for s in ("greedy", "argmax", "speculative_sampling")):
            role = "Target sampling / accept"
        elif "gdn_verify_conv" in entry or "gdn_projected_conv" in entry:
            role = "GDN convolution"
        elif "gdn_qk_norm" in entry:
            role = "GDN QK prepare"
        elif "recurrent" in entry:
            role = "GDN recurrence"
        elif "gdn_gated_rms" in entry or "rmsnorm_d128" in entry:
            section = "out"
            role = "GDN output gating/norm"
        elif "quantize" in entry:
            role = "MLP quantize" if section == "mlp" else f"{layer} quantize"
        elif "nvfp4" in entry:
            if "swiglu" in n:
                section = "mlp_down"
                role = "MLP NVFP4 gate/up/SwiGLU"
            else:
                role = "MLP NVFP4 down/residual"
        elif "swiglu" in n:
            section = "mlp_down"
            role = "MLP FP8 gate/up/SwiGLU"
        elif "residual_add" in entry:
            role = "MLP FP8 down/residual" if section == "mlp_down" else f"{layer} output projection/residual"
        elif "residual_norm" in entry:
            section = "mlp"
            role = "MLP norm"
        elif "rmsnorm_warp" in entry or "attention_qk_prepare" in entry or "rope_fixed" in entry or "kv_append" in entry:
            role = "Attention QK norm / RoPE / KV write"
        elif "merge" in entry or "split_reduce" in entry:
            role = "Attention merge"
        elif "grouped_mma" in entry or "attention_split" in entry or "fp8_kv_verify" in entry:
            role = "Attention partial / fused append"
        elif "attention_gate" in entry or "sigmoid_mul" in entry:
            section = "out"
            role = "Attention output gate"
        elif "norm" in entry:
            if "head_mma" in nxt.name or nxt.x == 15520:
                role = "Target final norm"
            elif "residual_norm" in entry:
                section = "mlp"
                role = "MLP norm"
            elif section == "entry":
                role = "Target embedding / entry norm"
            elif nxt.x in (896, 768):
                layer, section = "Attention", "input"
                role = "Attention input norm"
            else:
                section = "mlp"
                role = "MLP norm"
        elif "fp8_a" in entry:
            if section == "mlp_down":
                role = "MLP FP8 down/residual"
            elif section == "out":
                role = f"{layer} output projection/residual"
            else:
                role = "GDN QKV/Z projections" if layer == "GDN" else "Attention QKV projections"
        output.append((k, role))
    return tuple(output)


def analyze(root: Path, engine: str, kv: str) -> Attribution:
    """Reuse the prior reader but fix our contaminated decode-window start."""
    path = root / engine / f"{kv}.sqlite"
    result = BASE["read_trace"](f"{engine}-{kv}", path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        kernels = [Kernel(*row) for row in db.execute(
            "SELECT k.start,k.end,s.value,t.value,k.gridX,k.gridY,k.gridZ,k.graphId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id "
            "JOIN StringIds t ON k.shortName=t.id WHERE k.start>=? AND k.end<=? ORDER BY k.start",
            (result.start, result.end))]
        assert all(k.graph is not None for k in kernels if k.x == 15520)
        target_graphs = {k.graph for k in kernels if k.x == 15520 and k.graph is not None}
        assert target_graphs
        mapped = target_roles(kernels, target_graphs)
        # Acceptance sampling lives in a different graph in NInfer.
        mapped = tuple((k, "Target sampling / accept" if "speculative_sampling" in k.name else r) for k, r in mapped)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        copies, memsets = (tuple(db.execute(
            f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE start>=? AND end<=?",
            (result.start, result.end))) if f"CUPTI_ACTIVITY_KIND_{table}" in tables else ()
            for table in ("MEMCPY", "MEMSET"))
        assert sum(r == "Target LM head" for _, r in mapped) == result.rounds
        assert sum(r == "GDN recurrence" for _, r in mapped) == result.rounds * 48
        assert sum(r == "Attention partial / fused append" for _, r in mapped) == result.rounds * 16
        assert all(r in ROLES for _, r in mapped)
        assert not any(r == "UNMAPPED" for _, r in mapped), sorted({k.name for k, r in mapped if r == "UNMAPPED"})
    rep = json.loads(path.with_suffix(".json").read_text())["repetitions"][0]
    spec = rep["speculation"] if engine == "ours" else rep["speculative"]
    return Attribution(engine, kv, result.rounds, result.start, result.end, result.wall_ms,
                       mapped, copies, memsets, spec.get("accepted", spec.get("accepted_tokens")),
                       spec.get("drafted", spec.get("drafted_tokens")))


def total(a: Attribution, role: str) -> float:
    """Milliseconds per reported round."""
    return sum(k.end - k.start for k, r in a.kernels if r == role) / (1e6 * a.rounds)


def table(header: str, rows: list[str]) -> None:
    print(header)
    print("|" + " --- |" * (header.count("|") - 1))
    print("\n".join(rows))
    print()


def compare(ours: Attribution, ninfer: Attribution) -> None:
    """Print complete role totals, accounting, ranks, and lossless mapping inventory."""
    print(f"## {ours.kv.upper()} KV\n")
    for a in (ours, ninfer):
        print(f"- {a.engine}: {a.rounds} rounds, window [{a.start}, {a.end}], "
              f"{len(a.kernels)} kernels, accepted={a.accepted}, report drafted={a.drafted}, "
              f"executed Q4 proposals={sum(r == 'MTP proposal head' for _, r in a.kernels)}.")
    print()
    rows = []
    for role in ROLES:
        calls = [sum(r == role for _, r in a.kernels) for a in (ours, ninfer)]
        rows.append(f"| {role} | {calls[0]} / {calls[0]/ours.rounds:.3f} | {total(ours, role):.6f} | "
                    f"{calls[1]} / {calls[1]/ninfer.rounds:.3f} | {total(ninfer, role):.6f} | "
                    f"{total(ours, role)-total(ninfer, role):+.6f} |")
    table("| Role | Ours calls total / per round | Ours ms/round | NInfer calls total / per round | NInfer ms/round | Delta ours - NInfer |", rows)
    accounting = []
    for a in (ours, ninfer):
        intervals = [(k.start, k.end) for k, _ in a.kernels]
        busy = BASE["union_ns"](intervals) / (1e6 * a.rounds)
        all_busy = BASE["union_ns"](intervals + list(a.copies) + list(a.memsets)) / (1e6 * a.rounds)
        span = (a.end - a.start) / (1e6 * a.rounds)
        accounting.append((sum(total(a, r) for r in ROLES), busy, span, span - busy,
                           all_busy, span - all_busy, a.wall / a.rounds,
                           a.wall / a.rounds - busy))
    labels = ("Kernel SUM", "Kernel UNION", "Matched GPU-window span", "Span minus kernel UNION",
              "Kernel + copy + memset UNION", "Span minus all GPU activity UNION",
              "Report decode wall", "Report wall minus kernel UNION")
    table("| Accounting ms/round | Ours | NInfer | Delta |", [
        f"| {name} | {accounting[0][i]:.6f} | {accounting[1][i]:.6f} | {accounting[0][i]-accounting[1][i]:+.6f} |"
        for i, name in enumerate(labels)])
    for a in (ours, ninfer):
        print(f"{a.engine} misc: {len(a.copies)} copies, {sum(e-s for s,e in a.copies)/(1e6*a.rounds):.6f} ms/round SUM; "
              f"{len(a.memsets)} memsets, {sum(e-s for s,e in a.memsets)/(1e6*a.rounds):.6f} ms/round SUM.\n")
    ranked = sorted(ROLES, key=lambda r: total(ours, r)-total(ninfer, r), reverse=True)
    table("| Rank | Role | Delta ms/round |", [f"| {i} | {r} | {total(ours,r)-total(ninfer,r):+.6f} |" for i,r in enumerate(ranked,1)])
    print("### Exact kernel inventory\n\nEvery selected kernel is counted once. Signatures below are untruncated; grids distinguish fused matrices and row counts.\n")
    for a in (ours, ninfer):
        print(f"#### {a.engine}\n")
        groups: defaultdict[tuple[str, str, int, int, int], list[int]] = defaultdict(list)
        for k, role in a.kernels:
            groups[(role, k.name, k.x, k.y, k.z)].append(k.end-k.start)
        for (role, name, x, y, z), durations in sorted(groups.items()):
            print(f"- {role}; grid [{x},{y},{z}]; calls {len(durations)}; "
                  f"{sum(durations)/(1e6*a.rounds):.6f} ms/round; `{name}`")
        print()
    print("Unmapped kernels: none. Fusion prevents splitting elapsed time within a kernel; zero rows mean fused or absent work, not zero arithmetic cost.\n")


def main() -> None:
    """Run immutable four-trace analysis; reject missing graph-node evidence."""
    os.environ["VERIFY_WINDOWS"] = json.dumps(OUR_WINDOWS)
    root = Path(sys.argv[1])
    print("# Whole speculative verify-round GPU reattribution\n")
    print(METHOD)
    for kv in ("bf16", "fp8"):
        compare(analyze(root, "ours", kv), analyze(root, "ninfer", kv))


if __name__ == "__main__":
    main()
