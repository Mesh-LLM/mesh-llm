#!/usr/bin/env python3
"""CPU-only verify-round attribution of ours vs NInfer Nsight SQLite captures.

Self-contained successor of KNOWLEDGE/.../verify-reattribution.py (f001625a15):
same reader, window rule, role mapper and accounting, plus coarse operator
groups, copy kinds, and a gap ledger (intra-graph node gaps vs launch gaps).

  reattr.py run --ours DIR --ninfer DIR --out DIR
  reattr.py validate COMMITTED.md --ours DIR --ninfer DIR --out DIR

Each DIR holds {bf16,fp8}.{sqlite,json}. `run` writes attribution.json and
attribution.md and exits 3 if any kernel is UNMAPPED (outputs still written).
`validate` additionally compares every role/accounting value against the
committed Markdown tables and fails on |diff| >= 0.01 ms/round.
Our window: after the greedy_bf16_finish of the two-row MTP seed proposal that
follows the last draft-prompt K/V projection/append, through the last
greedy_bf16_finish. Override with VERIFY_WINDOWS='{"ours-bf16":[s,e]}'.
No CUDA imports, GPU commands, or writes to the databases.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Final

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
# Coarse operator families requested for the verify-round ledger.
GROUPS: Final = {
    "Verify attention (QK/RoPE/KV write, partial, merge, gate)": (
        "Attention QK norm / RoPE / KV write", "Attention partial / fused append",
        "Attention merge", "Attention output gate"),
    "GDN recurrence / prepare / control / fold": (
        "GDN norm + A/B projection + control", "GDN convolution", "GDN QK prepare",
        "GDN recurrence", "GDN output gating/norm", "GDN accepted-state fold"),
    "Projections: GDN QKV/Z + output": (
        "GDN QKV/Z projections", "GDN output projection/residual"),
    "Projections: attention QKV + output": (
        "Attention QKV projections", "Attention output projection/residual"),
    "Projections: MLP NVFP4 gate/up + down": (
        "MLP NVFP4 gate/up/SwiGLU", "MLP NVFP4 down/residual"),
    "Projections: MLP FP8 gate/up + down": (
        "MLP FP8 gate/up/SwiGLU", "MLP FP8 down/residual"),
    "Activation quantize": ("GDN quantize", "Attention quantize", "MLP quantize"),
    "Target norms / residual": (
        "Target embedding / entry norm", "Attention input norm", "MLP norm",
        "Target final norm"),
    "Target LM head": ("Target LM head",),
    "Sampling / greedy / verify control": (
        "Target sampling / accept", "MTP sampling / remap",
        "Verify input / proposal control"),
    "MTP draft Q8 projections": (
        "MTP projections FC", "MTP projections QKV / teacher KV",
        "MTP projections output", "MTP projections gate/up", "MTP projections down"),
    "MTP draft Q4 proposal head": ("MTP proposal head",),
    "MTP draft attention": (
        "MTP attention partial", "MTP attention merge", "MTP attention preparation/gate"),
    "MTP draft norms / residual / SwiGLU / embedding": (
        "MTP norms / residual / SwiGLU", "MTP embedding / concat / split"),
    "UNMAPPED": ("UNMAPPED",),
}
assert sorted(r for rs in GROUPS.values() for r in rs) == sorted(ROLES)
GAP_KINDS: Final = ("intra-graph node gap", "graph launch boundary gap",
                    "eager launch gap", "window edge")
COPY_KINDS: Final = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
ACCOUNTING: Final = ("Kernel SUM", "Kernel UNION", "Matched GPU-window span",
                     "Span minus kernel UNION", "Kernel + copy + memset UNION",
                     "Span minus all GPU activity UNION", "Report decode wall",
                     "Report wall minus kernel UNION")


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
    corr: int


@dataclass(frozen=True, slots=True)
class Trace:
    engine: str
    kv: str
    rounds: int
    start: int
    end: int
    wall: float
    window_method: str
    kernels: tuple[tuple[Kernel, str], ...]
    copies: tuple[tuple[int, int, int], ...]
    memsets: tuple[tuple[int, int], ...]
    accepted: int
    drafted: int


def union_ns(intervals: list[tuple[int, int]]) -> int:
    """Union, not sum: overlapping streams must not inflate GPU-busy time."""
    total = right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def merged(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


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
    if any(s in entry for s in ("attention_qk", "kv_append", "::kv::write", "rope_fixed",
                                "sigmoid_mul", "attention_gate", "rmsnorm_warp")):
        return "MTP attention preparation/gate"
    if any(s in entry for s in ("norm", "residual_add", "silu_mul")):
        return "MTP norms / residual / SwiGLU"
    if any(s in entry for s in ("embed", "concat", "split_bf16", "gather_columns")):
        return "MTP embedding / concat / split"
    return "UNMAPPED"


def target_role(k: Kernel, nxt: Kernel, state: list[str]) -> str:
    """Verbatim f001625a15 target mapper; state=[layer, section] in enqueue order."""
    n = k.name.lower()
    entry = n.replace("<unnamed>", "anonymous").split("<", 1)[0]
    layer, section = state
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
    elif any(s in entry for s in ("rmsnorm_warp", "attention_qk_prepare", "rope_fixed", "kv_append")):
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
    state[:] = [layer, section]
    return role


def map_roles(kernels: list[Kernel]) -> tuple[tuple[Kernel, str], ...]:
    """Target graphs are identified by their vocabulary head (grid 15520)."""
    assert all(k.graph is not None for k in kernels if k.x == 15520)
    target_graphs = {k.graph for k in kernels if k.x == 15520}
    assert target_graphs, "no target LM head graph in window"
    state = ["GDN", "input"]
    out = []
    for i, k in enumerate(kernels):
        nxt = kernels[i + 1] if i + 1 < len(kernels) else k
        role = target_role(k, nxt, state) if k.graph in target_graphs else draft_role(k)
        # Acceptance sampling lives in a different graph in NInfer.
        out.append((k, "Target sampling / accept" if "speculative_sampling" in k.name else role))
    return tuple(out)


def ours_window(db: sqlite3.Connection) -> tuple[int, int]:
    """End of the seed-proposal greedy finish after the last prompt K/V projection."""
    rows = db.execute(
        "SELECT k.start,k.end,t.value,k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds t ON k.shortName=t.id ORDER BY k.start").fetchall()
    # Prompt-sized K/V work: the Q8 K/V projection, or a >=256-row KV append
    # (robust to a renamed projection entry; decode appends have grid <= 40).
    prompt_kv = [i for i, r in enumerate(rows) if "projection_kv" in r[2]
                 or ("kv_append" in r[2] and r[3] >= 256)]
    if not prompt_kv:
        raise SystemExit("ours: no draft-prompt K/V projection or prompt-sized KV append found")
    finishes = [i for i, r in enumerate(rows) if r[2] == "greedy_bf16_finish"]
    first = next((i for i in finishes if i > prompt_kv[-1]), None)
    if first is None or first == finishes[-1]:
        raise SystemExit("ours: no decode rounds after the draft seed proposal")
    return rows[first][1], rows[finishes[-1]][1]


def ninfer_window(db: sqlite3.Connection, report: dict, rounds: int, label: str) -> tuple[int, int]:
    """Last generate request, after its last initial sampling_group_finalize."""
    requests = db.execute(
        "SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
        "WHERE coalesce(n.text,s.value)='generate' AND n.end IS NOT NULL ORDER BY n.start").fetchall()
    if len(requests) != len(report["warmups"]) + 1:
        raise SystemExit(f"{label}: request/warmup count mismatch")
    request_start, end = requests[-1]
    shorts = db.execute(
        "SELECT k.start,k.end,t.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds t "
        "ON k.shortName=t.id WHERE k.start>? AND k.start<? ORDER BY k.start",
        (request_start, end)).fetchall()
    first_verify = min(s for s, _, n in shorts if "prepare_verify_inputs" in n)
    start = max(e for s, e, n in shorts if s < first_verify and "sampling_group_finalize" in n)
    if report["repetitions"][0]["engine_timing"]["decode_rounds"] != rounds:
        raise SystemExit(f"{label}: adapter round counters disagree")
    return start, end


def read(root: Path, engine: str, kv: str) -> Trace:
    label = f"{engine}-{kv}"
    path = root / f"{kv}.sqlite"
    report = json.loads(path.with_suffix(".json").read_text())
    if len(report["repetitions"]) != 1:
        raise SystemExit(f"{label}: expected exactly one measured repetition")
    rep = report["repetitions"][0]
    ninfer = report.get("schema") == "ninfer-parity-adapter-v1"
    if ninfer != (engine == "ninfer"):
        raise SystemExit(f"{label}: report schema does not match engine")
    spec = rep["speculative"] if ninfer else rep["speculation"]
    rounds = int(spec["rounds"])
    wall = (rep["timings"]["decode_seconds"] if ninfer else rep["decode_total_seconds"]) * 1000
    override = json.loads(os.environ.get("VERIFY_WINDOWS", "{}"))
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if label in override:
            start, end = map(int, override[label])
            method = "explicit VERIFY_WINDOWS bounds"
        elif ninfer:
            start, end = ninfer_window(db, report, rounds, label)
            method = "last generate; after final initial sampling_group_finalize; through generate end"
        else:
            start, end = ours_window(db)
            method = "after seed-proposal greedy_bf16_finish following last prompt K/V projection; through last greedy_bf16_finish"
        kernels = [Kernel(*row) for row in db.execute(
            "SELECT k.start,k.end,s.value,t.value,k.gridX,k.gridY,k.gridZ,k.graphId,k.correlationId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id "
            "JOIN StringIds t ON k.shortName=t.id WHERE k.start>=? AND k.end<=? ORDER BY k.start",
            (start, end))]
        if not kernels or start >= end:
            raise SystemExit(f"{label}: empty or invalid decode window")
        if ninfer and sum("prepare_verify_inputs" in k.short for k in kernels) != rounds:
            raise SystemExit(f"{label}: visible verify rounds != adapter rounds")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        copies = tuple(db.execute(
            "SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
            (start, end))) if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else ()
        memsets = tuple(db.execute(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start>=? AND end<=?",
            (start, end))) if "CUPTI_ACTIVITY_KIND_MEMSET" in tables else ()
    mapped = map_roles(kernels)
    for role, per_round in (("Target LM head", 1), ("GDN recurrence", 48),
                            ("Attention partial / fused append", 16)):
        seen = sum(r == role for _, r in mapped)
        if seen != rounds * per_round:
            raise SystemExit(f"{label}: {role} calls {seen} != {rounds}*{per_round}")
    return Trace(engine, kv, rounds, start, end, wall, method, mapped, copies, memsets,
                 int(spec.get("accepted", spec.get("accepted_tokens", -1))),
                 int(spec.get("drafted", spec.get("drafted_tokens", -1))))


def per_round(t: Trace, ns: float) -> float:
    return ns / (1e6 * t.rounds)


def role_ms(t: Trace) -> dict[str, dict]:
    calls: Counter[str] = Counter()
    dur: defaultdict[str, int] = defaultdict(int)
    for k, r in t.kernels:
        calls[r] += 1
        dur[r] += k.end - k.start
    return {r: {"calls": calls[r], "calls_per_round": calls[r] / t.rounds,
                "ms_per_round": per_round(t, dur[r])} for r in ROLES}


def gaps(t: Trace) -> dict:
    """Partition span minus kernel UNION by the kernels bounding each idle interval."""
    cov = merged([(s, e) for s, e, _ in t.copies] + list(t.memsets))
    starts = [s for s, _ in cov]

    def covered(a: int, b: int) -> int:
        i = max(0, bisect.bisect_right(starts, a) - 1)
        total = 0
        while i < len(cov) and cov[i][0] < b:
            total += max(0, min(b, cov[i][1]) - max(a, cov[i][0]))
            i += 1
        return total

    kinds = {g: {"count": 0, "ns": 0, "copy_covered_ns": 0} for g in GAP_KINDS}
    pairs: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    right, prev = t.start, None
    items = sorted(t.kernels, key=lambda kr: kr[0].start)

    def add(kind: str, a: int, b: int) -> None:
        kinds[kind]["count"] += 1
        kinds[kind]["ns"] += b - a
        kinds[kind]["copy_covered_ns"] += covered(a, b)

    for k, role in items:
        if k.start > right:
            if prev is None:
                kind = "window edge"
            elif prev[0].graph is not None and prev[0].graph == k.graph and prev[0].corr == k.corr:
                kind = "intra-graph node gap"
            elif prev[0].graph is None and k.graph is None:
                kind = "eager launch gap"
            else:
                kind = "graph launch boundary gap"
            add(kind, right, k.start)
            if prev is not None and kind != "intra-graph node gap":
                pairs[(prev[1], role)].append(k.start - right)
        if k.end > right:
            right, prev = k.end, (k, role)
    if t.end > right:
        add("window edge", right, t.end)
    out = {g: {"count": v["count"], "ms_per_round": per_round(t, v["ns"]),
               "copy_memset_covered_ms_per_round": per_round(t, v["copy_covered_ns"]),
               "mean_us": v["ns"] / v["count"] / 1e3 if v["count"] else 0.0}
           for g, v in kinds.items()}
    top = sorted(pairs.items(), key=lambda kv: -sum(kv[1]))[:12]
    return {"kinds": out, "top_launch_gap_transitions": [
        {"after": a, "before": b, "count": len(d), "ms_per_round": per_round(t, sum(d))}
        for (a, b), d in top]}


def accounting(t: Trace, roles: dict) -> dict[str, float]:
    intervals = [(k.start, k.end) for k, _ in t.kernels]
    busy = per_round(t, union_ns(intervals))
    all_busy = per_round(t, union_ns(intervals + [(s, e) for s, e, _ in t.copies] + list(t.memsets)))
    span = per_round(t, t.end - t.start)
    wall = t.wall / t.rounds
    vals = (sum(roles[r]["ms_per_round"] for r in ROLES), busy, span, span - busy,
            all_busy, span - all_busy, wall, wall - busy)
    return dict(zip(ACCOUNTING, vals))


def summarize(t: Trace) -> dict:
    roles = role_ms(t)
    copy_kinds: defaultdict[str, list[int]] = defaultdict(list)
    for s, e, kind in t.copies:
        copy_kinds[COPY_KINDS.get(kind, f"kind{kind}")].append(e - s)
    inventory: defaultdict[tuple, list[int]] = defaultdict(list)
    for k, role in t.kernels:
        inventory[(role, k.name, k.x, k.y, k.z)].append(k.end - k.start)
    return {
        "rounds": t.rounds, "window": [t.start, t.end], "window_method": t.window_method,
        "kernels": len(t.kernels), "accepted": t.accepted, "report_drafted": t.drafted,
        "executed_q4_proposals": roles["MTP proposal head"]["calls"],
        "roles": roles,
        "groups": {g: sum(roles[r]["ms_per_round"] for r in rs) for g, rs in GROUPS.items()},
        "accounting": accounting(t, roles),
        "copies": {k: {"count": len(v), "ms_per_round": per_round(t, sum(v))}
                   for k, v in sorted(copy_kinds.items())},
        "memsets": {"count": len(t.memsets), "ms_per_round": per_round(t, sum(e - s for s, e in t.memsets))},
        "gaps": gaps(t),
        "unmapped": sorted({k.name for k, r in t.kernels if r == "UNMAPPED"}),
        "inventory": [{"role": r, "name": n, "grid": [x, y, z], "calls": len(d),
                       "ms_per_round": per_round(t, sum(d))}
                      for (r, n, x, y, z), d in sorted(inventory.items())],
    }


def compare(ours: dict, nin: dict) -> dict:
    gap_rows = {f"Gap: {g}": (ours["gaps"]["kinds"][g]["ms_per_round"], nin["gaps"]["kinds"][g]["ms_per_round"])
                for g in GAP_KINDS}
    ledger = {g: (ours["groups"][g], nin["groups"][g]) for g in GROUPS}
    ledger.update(gap_rows)
    return {
        "role_delta": {r: ours["roles"][r]["ms_per_round"] - nin["roles"][r]["ms_per_round"] for r in ROLES},
        "group_delta": {g: o - n for g, (o, n) in ledger.items()},
        "accounting_delta": {a: ours["accounting"][a] - nin["accounting"][a] for a in ACCOUNTING},
        "ranked_groups": sorted(ledger, key=lambda g: -(ledger[g][0] - ledger[g][1])),
        "ranked_roles": sorted(ROLES, key=lambda r: -(ours["roles"][r]["ms_per_round"] - nin["roles"][r]["ms_per_round"])),
    }


def markdown(result: dict) -> str:
    out = ["# Verify-round attribution: ours vs NInfer\n",
           "Positive delta means ours is slower. One profiled run per engine and KV mode. "
           "Gap rows partition `span minus kernel UNION`; copy/memset-covered portions are "
           "reported beside them, not subtracted. Fused kernels are indivisible.\n"]
    for kv, block in result["kv"].items():
        o, n, c = block["ours"], block["ninfer"], block["compare"]
        out.append(f"## {kv.upper()} KV\n")
        for name, s in (("ours", o), ("ninfer", n)):
            out.append(f"- {name}: {s['rounds']} rounds, window {s['window']} ({s['window_method']}), "
                       f"{s['kernels']} kernels, accepted={s['accepted']}, drafted={s['report_drafted']}, "
                       f"executed Q4={s['executed_q4_proposals']}, unmapped={len(s['unmapped'])}.")
        out.append("\n### Top gaps (operator groups and gap kinds)\n")
        out.append("| Rank | Group | Ours ms/round | NInfer ms/round | Delta |\n| --- | --- | --- | --- | --- |")
        for i, g in enumerate(c["ranked_groups"], 1):
            ov = o["groups"].get(g, o["gaps"]["kinds"].get(g.removeprefix("Gap: "), {}).get("ms_per_round"))
            nv = n["groups"].get(g, n["gaps"]["kinds"].get(g.removeprefix("Gap: "), {}).get("ms_per_round"))
            out.append(f"| {i} | {g} | {ov:.6f} | {nv:.6f} | {c['group_delta'][g]:+.6f} |")
        out.append("\n### Accounting\n\n| ms/round | Ours | NInfer | Delta |\n| --- | --- | --- | --- |")
        for a in ACCOUNTING:
            out.append(f"| {a} | {o['accounting'][a]:.6f} | {n['accounting'][a]:.6f} | {c['accounting_delta'][a]:+.6f} |")
        out.append("\n### Gap ledger\n\n| Kind | Ours count | Ours ms/round (copy-covered) | Ours mean us | "
                   "NInfer count | NInfer ms/round (copy-covered) | NInfer mean us |\n| --- | --- | --- | --- | --- | --- | --- |")
        for g in GAP_KINDS:
            a, b = o["gaps"]["kinds"][g], n["gaps"]["kinds"][g]
            out.append(f"| {g} | {a['count']} | {a['ms_per_round']:.6f} ({a['copy_memset_covered_ms_per_round']:.6f}) | "
                       f"{a['mean_us']:.3f} | {b['count']} | {b['ms_per_round']:.6f} "
                       f"({b['copy_memset_covered_ms_per_round']:.6f}) | {b['mean_us']:.3f} |")
        for name, s in (("ours", o), ("ninfer", n)):
            out.append(f"\n{name} largest non-intra-graph gap transitions (after -> before role):\n")
            for p in s["gaps"]["top_launch_gap_transitions"]:
                out.append(f"- {p['after']} -> {p['before']}: {p['count']} gaps, {p['ms_per_round']:.6f} ms/round")
            copies = ", ".join(f"{k} {v['count']} / {v['ms_per_round']:.6f}" for k, v in s["copies"].items())
            out.append(f"\n{name} copies (count / ms/round SUM): {copies or 'none'}; memsets "
                       f"{s['memsets']['count']} / {s['memsets']['ms_per_round']:.6f}.")
        out.append("\n### Roles\n\n| Role | Ours calls / round | Ours ms/round | NInfer calls / round | "
                   "NInfer ms/round | Delta |\n| --- | --- | --- | --- | --- | --- |")
        for r in c["ranked_roles"]:
            a, b = o["roles"][r], n["roles"][r]
            out.append(f"| {r} | {a['calls']} / {a['calls_per_round']:.3f} | {a['ms_per_round']:.6f} | "
                       f"{b['calls']} / {b['calls_per_round']:.3f} | {b['ms_per_round']:.6f} | {c['role_delta'][r]:+.6f} |")
        for name, s in (("ours", o), ("ninfer", n)):
            out.append(f"\n#### {name} kernel inventory\n")
            out.extend(f"- {i['role']}; grid {i['grid']}; calls {i['calls']}; {i['ms_per_round']:.6f} ms/round; `{i['name']}`"
                       for i in s["inventory"])
            if s["unmapped"]:
                out.append(f"\nUNMAPPED entries: {s['unmapped']}")
        out.append("")
    return "\n".join(out) + "\n"


def run(ours_root: Path, ninfer_root: Path, out: Path) -> dict:
    result = {"inputs": {"ours": str(ours_root), "ninfer": str(ninfer_root)}, "kv": {}}
    for kv in ("bf16", "fp8"):
        o = summarize(read(ours_root, "ours", kv))
        n = summarize(read(ninfer_root, "ninfer", kv))
        result["kv"][kv] = {"ours": o, "ninfer": n, "compare": compare(o, n)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "attribution.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "attribution.md").write_text(markdown(result))
    return result


def committed_tables(md: str) -> dict[str, dict[str, tuple[float, ...]]]:
    """Parse role rows (calls, ms) and accounting rows from the committed report."""
    tables: dict[str, dict[str, tuple[float, ...]]] = {}
    for kv, body in re.findall(r"^## (BF16|FP8) KV\n(.*?)(?=^### Exact kernel inventory)", md, re.M | re.S):
        rows = {}
        for line in body.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 6 and "/" in cells[1] and cells[0] in ROLES:
                rows[cells[0]] = (float(cells[1].split("/")[0]), float(cells[2]),
                                  float(cells[3].split("/")[0]), float(cells[4]), float(cells[5]))
            elif len(cells) == 4 and cells[0] in ACCOUNTING:
                rows[cells[0]] = tuple(map(float, cells[1:]))
        tables[kv.lower()] = rows
    return tables


def validate(committed: Path, result: dict, out: Path) -> bool:
    expected = committed_tables(committed.read_text())
    lines, worst, checked = [], 0.0, 0
    for kv in ("bf16", "fp8"):
        o, n = result["kv"][kv]["ours"], result["kv"][kv]["ninfer"]
        exp = expected[kv]
        if len(exp) != len(ROLES) + len(ACCOUNTING):
            raise SystemExit(f"{kv}: parsed {len(exp)} committed rows")
        for r in ROLES:
            calls_o, ms_o, calls_n, ms_n, delta = exp[r]
            got = (o["roles"][r]["ms_per_round"], n["roles"][r]["ms_per_round"],
                   o["roles"][r]["ms_per_round"] - n["roles"][r]["ms_per_round"])
            if (o["roles"][r]["calls"], n["roles"][r]["calls"]) != (calls_o, calls_n):
                lines.append(f"CALLS MISMATCH {kv} {r}: {(calls_o, calls_n)}")
                worst = float("inf")
            for g, e in zip(got, (ms_o, ms_n, delta)):
                worst = max(worst, abs(g - e))
                checked += 1
        for a in ACCOUNTING:
            got = (o["accounting"][a], n["accounting"][a], o["accounting"][a] - n["accounting"][a])
            for g, e in zip(got, exp[a]):
                worst = max(worst, abs(g - e))
                checked += 1
        # Gap ledger must partition span - kernel UNION exactly.
        for s in (o, n):
            gsum = sum(v["ms_per_round"] for v in s["gaps"]["kinds"].values())
            resid = s["accounting"]["Span minus kernel UNION"]
            lines.append(f"{kv} gap partition: sum {gsum:.9f} vs span-union {resid:.9f}")
            worst = max(worst, abs(gsum - resid))
        lines.append(f"{kv}: windows ours {o['window']} ninfer {n['window']}; rounds {o['rounds']}/{n['rounds']}")
    ok = worst < 0.01
    lines.append(f"checked {checked} committed values + calls; max |diff| = {worst:.9f} ms/round; "
                 f"{'VALIDATION_PASS' if ok else 'VALIDATION_FAIL'} (tolerance 0.01)")
    (out / "validation.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "validate"))
    p.add_argument("committed", nargs="?", type=Path)
    p.add_argument("--ours", type=Path, required=True)
    p.add_argument("--ninfer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "validate" and not a.committed:
        p.error("validate needs the committed Markdown report")
    result = run(a.ours, a.ninfer, a.out)
    unmapped = any(result["kv"][kv][e]["unmapped"] for kv in result["kv"] for e in ("ours", "ninfer"))
    ok = validate(a.committed, result, a.out) if a.mode == "validate" else True
    print(f"wrote {a.out}/attribution.json and attribution.md")
    if unmapped:
        print("UNMAPPED kernels present; see attribution.md inventory", file=sys.stderr)
        sys.exit(3)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
