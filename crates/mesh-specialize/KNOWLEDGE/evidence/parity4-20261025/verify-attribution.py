#!/usr/bin/env python3
"""CPU-only Nsight SQLite attribution. No CUDA imports or GPU commands.

Usage: python3 verify-attribution.py LABEL=TRACE.sqlite [LABEL=TRACE.sqlite ...]
Each trace needs an adjacent .json benchmark report. Optional environment:
VERIFY_WINDOWS='{"ours-bf16":[START_NS,END_NS]}' supplies audited GPU bounds.
VERIFY_DETAILS=1 prints exact names, counts, and total milliseconds.

NInfer selects the last generate request, then starts immediately after the
last pre-decode sampling kernel, before its first draft graph. Our engine has
no NVTX phase markers: supply explicit audited bounds as described in the
accompanying report. All families use the
same timestamp containment rule. Opaque graph traces are never kernel time.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Final


FAMILIES: Final = (
    "nvfp4 swiglu", "nvfp4 down", "nvfp4 projection / unresolved role",
    "fp8 projections", "attention / KV", "GDN recurrence", "GDN conv",
    "GDN control", "norms", "quantize", "head / lm", "mtp draft-specific",
    "sampling", "verify control", "other",
)


@dataclass(frozen=True, slots=True)
class Kernel:
    start: int
    end: int
    name: str
    short: str
    graph: int | None
    node: int | None


@dataclass(frozen=True, slots=True)
class Result:
    label: str
    rounds: int
    wall_ms: float
    start: int
    end: int
    kernels: tuple[Kernel, ...]
    graphs: tuple[tuple[int, int, int], ...]
    method: str
    accepted: int
    drafted: int


def family(name: str) -> str:
    """Ordered, shared rules; ambiguous matrix roles stay explicitly unresolved."""
    n = name.lower()
    # Classify the entry, not argument types such as QuantizedCausalCacheView.
    entry = n.split("<", 1)[0]
    if any(s in entry for s in (
        "fp8_kv_", "causal_natural_merge_kernel", "::kv::write_",
    )):
        return "attention / KV"
    if "quantiz" in n:
        return "quantize"
    if "sampling" in n or "argmax" in n or "topk" in n or "greedy" in n:
        return "sampling"
    if "prepare_verify" in n:
        return "verify control"
    if "nvfp4" in n:
        if "swiglu" in n:
            return "nvfp4 swiglu"
        if "down" in n or "linearresidualadd" in n:
            return "nvfp4 down"
        return "nvfp4 projection / unresolved role"
    if "fp8_a" in n or "fp8_linear" in n or "fp8_verify" in n:
        return "fp8 projections"
    if "gdn_control" in n or "gdn_gating" in n or "gdn_gate" in n:
        return "GDN control"
    if "causal_conv" in n or "conv1d" in n or "gdn_conv" in n:
        return "GDN conv"
    if "gated_delta_net" in n or "gdn_" in n:
        return "GDN recurrence"
    if "rmsnorm" in n or "rms_norm" in n or "layernorm" in n or "gated_norm" in n:
        return "norms"
    if "lm_head" in n or "head_" in n or "q8_a16" in n:
        return "head / lm"
    if "mtp_" in n or "native_mtp" in n:
        return "mtp draft-specific"
    if any(s in n for s in ("attention", "kv_", "_kv", "rope", "flash_attn")):
        return "attention / KV"
    return "other"


def union_ns(intervals: list[tuple[int, int]]) -> int:
    """Union, not sum: overlapping streams must not inflate GPU-busy time."""
    total = 0
    right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def read_trace(label: str, path: Path) -> Result:
    """Read an immutable existing database; fail rather than include warmup."""
    report = json.loads(path.with_suffix(".json").read_text())
    repetitions = report["repetitions"]
    if len(repetitions) != 1:
        raise SystemExit(f"{label}: expected exactly one measured repetition")
    rep = repetitions[0]
    ninfer = report.get("schema") == "ninfer-parity-adapter-v1"
    speculation = rep["speculative"] if ninfer else rep["speculation"]
    rounds = int(speculation["rounds"])
    wall = (rep["timings"]["decode_seconds"] if ninfer
            else rep["decode_total_seconds"]) * 1000
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        kernels = tuple(Kernel(*row) for row in db.execute(
            "SELECT k.start,k.end,s.value,t.value,k.graphId,k.graphNodeId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.demangledName=s.id "
            "JOIN StringIds t ON k.shortName=t.id ORDER BY k.start"))
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
        graphs = tuple(db.execute(
            "SELECT start,end,graphId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE ORDER BY start"
        )) if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables else ()
        override = json.loads(os.environ.get("VERIFY_WINDOWS", "{}"))
        if label in override:
            start, end = map(int, override[label])
            method = "explicit audited GPU bounds"
        elif ninfer:
            requests = db.execute(
                "SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s "
                "ON n.textId=s.id WHERE coalesce(n.text,s.value)='generate' "
                "AND n.end IS NOT NULL ORDER BY n.start"
            ).fetchall()
            if len(requests) != len(report["warmups"]) + 1:
                raise SystemExit(f"{label}: request/warmup count mismatch")
            request_start, end = requests[-1]
            first_verify = min(k.start for k in kernels if k.start > request_start
                               and "prepare_verify_inputs" in k.short)
            # Initial token selection follows the final target+MTP prefill.
            # Include draft graph BEFORE first_verify, not just verify onward.
            start = max(k.end for k in kernels if request_start < k.start < first_verify
                        and "sampling_group_finalize" in k.short)
            method = "last generate; after final initial-token sampling; through generate end"
            engine_rounds = rep["engine_timing"]["decode_rounds"]
            if engine_rounds != rounds:
                raise SystemExit(f"{label}: adapter round counters disagree")
        else:
            # No host NVTX exists in this bundle. Do not infer timestamps from
            # report clocks: their Instant origin differs from Nsight's clock.
            raise SystemExit(
                f"{label}: supply VERIFY_WINDOWS GPU bounds after target AND draft "
                "prefill. No safe automatic phase marker exists in this bundle. "
                "Use --timeline LABEL=TRACE.sqlite to inspect candidate boundaries."
            )
    selected = tuple(k for k in kernels if k.start >= start and k.end <= end)
    selected_graphs = tuple(g for g in graphs if g[0] >= start and g[1] <= end)
    if not selected or start >= end:
        raise SystemExit(f"{label}: empty or invalid decode window")
    if ninfer:
        seen = sum("prepare_verify_inputs" in k.short for k in selected)
        if seen != rounds:
            raise SystemExit(f"{label}: {seen} visible verify rounds != {rounds} adapter rounds")
    return Result(label, rounds, wall, start, end, selected, selected_graphs, method,
                  int(speculation.get("accepted_tokens", -1)),
                  int(speculation.get("drafted_tokens", -1)))


def timeline(path: Path) -> None:
    """Compact CPU-only candidate boundary listing for an unmarked engine."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for row in db.execute(
            "SELECT k.start,k.end,s.value,k.graphId,k.graphNodeId,k.gridX,k.gridY "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id "
            "ORDER BY k.start"
        ):
            print(*row, sep="\t")


def main() -> None:
    """Print side-by-side ms/round, retaining opaque graphs as a separate ledger."""
    args = sys.argv[1:]
    if args and args[0] == "--timeline":
        timeline(Path(args[1].split("=", 1)[-1]))
        return
    if not args or any("=" not in arg for arg in args):
        raise SystemExit(__doc__)
    results = [read_trace(label, Path(path)) for label, path in
               (arg.split("=", 1) for arg in args)]
    columns: list[dict[str, str]] = []
    for result in results:
        totals: defaultdict[str, int] = defaultdict(int)
        for kernel in result.kernels:
            totals[family(kernel.name)] += kernel.end - kernel.start
        intervals = [(k.start, k.end) for k in result.kernels]
        busy = union_ns(intervals)
        # Including graph envelopes gives an upper bound, not kernel occupancy:
        # envelopes may themselves contain internal GPU idle intervals.
        occupied_envelope = union_ns(intervals + [(g[0], g[1]) for g in result.graphs])
        opaque = bool(result.graphs) and not any(k.graph or k.node for k in result.kernels)
        scale = 1e6 * result.rounds
        values = {name: f"{totals[name] / scale:.6f}" if totals[name] else
                  ("unavailable" if opaque else "0.000000") for name in FAMILIES}
        values.update({
            "verify rounds": str(result.rounds),
            "wall ms/round (profiled)": f"{result.wall_ms / result.rounds:.6f}",
            "visible kernel SUM ms/round": f"{sum(totals.values()) / scale:.6f}",
            "visible kernel UNION ms/round": f"{busy / scale:.6f}",
            "kernel+graph envelope UNION ms/round": f"{occupied_envelope / scale:.6f}",
            "wall minus envelope (lower bound)": f"{result.wall_ms / result.rounds - occupied_envelope / scale:.6f}",
            "wall minus kernel busy (idle if complete)": "unavailable" if opaque else
                f"{result.wall_ms / result.rounds - busy / scale:.6f}",
        })
        columns.append(values)
        print(f"\n{result.label}: window [{result.start}, {result.end}], {result.method}")
        print(f"kernels={len(result.kernels)}, graph-node kernels="
              f"{sum(bool(k.graph or k.node) for k in result.kernels)}, "
              f"accepted={result.accepted}, drafted={result.drafted}")
        print(f"decode visible kernel total={sum(totals.values()) / 1e6:.6f} ms")
        if opaque:
            print("INCOMPLETE: graph envelopes exist but graph-node kernels are absent. "
                  "Family values cover eager kernels ONLY, not the whole verify round.")
        for graph in sorted({g[2] for g in result.graphs}):
            members = [g for g in result.graphs if g[2] == graph]
            print(f"graph {graph}: launches={len(members)}, "
                  f"envelope_ms/round={sum(g[1]-g[0] for g in members) / scale:.6f}")
        if os.environ.get("VERIFY_DETAILS") == "1":
            named: defaultdict[str, list[int]] = defaultdict(list)
            for k in result.kernels:
                named[k.name].append(k.end - k.start)
            for name, durations in sorted(named.items(), key=lambda item: -sum(item[1])):
                print(f"NAME {family(name)} | {len(durations)} | "
                      f"{sum(durations)/1e6:.6f} ms | {name}")
    print("\n| ms/round unless noted | " + " | ".join(r.label for r in results) + " |")
    print("|---|" + "---:|" * len(results))
    for name in columns[0]:
        print("| " + name + " | " + " | ".join(c[name] for c in columns) + " |")


if __name__ == "__main__":
    main()
