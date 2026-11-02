#!/usr/bin/env python3
"""CPU-only: eager (non-graph) kernels inside the verify-round window, by role and entry."""
import importlib.util, sys, json
from collections import defaultdict
from pathlib import Path
spec = importlib.util.spec_from_file_location("reattr", "/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-reattr.py")
m = importlib.util.module_from_spec(spec); sys.modules["reattr"] = m; spec.loader.exec_module(m)
root = Path("/data/parity4-evidence-20261025/reattr-head-e7f863fe14-20261030/ours")
out = {}
for kv in ("bf16", "fp8"):
    t = m.read(root, "ours", kv)
    items = sorted(t.kernels, key=lambda kr: kr[0].start)
    eager = [(k, r) for k, r in items if k.graph is None]
    graphs = defaultdict(int)
    for k, r in items:
        if k.graph is not None: graphs[k.graph] += 1
    by = defaultdict(lambda: [0, 0])
    gap_by = defaultdict(lambda: [0, 0])
    right, prev = t.start, None
    for k, r in items:
        if prev is not None and k.start > right and prev[0].graph is None and k.graph is None:
            g = gap_by[r]; g[0] += 1; g[1] += k.start - right
        if k.end > right: right, prev = k.end, (k, r)
    for k, r in eager:
        e = by[(r, k.short, k.x, k.y)]; e[0] += 1; e[1] += k.end - k.start
    rows = sorted(by.items(), key=lambda kv_: -kv_[1][0])
    print(f"## {kv}: rounds={t.rounds} kernels={len(items)} eager={len(eager)} graph_ids={len(graphs)}")
    print("| Role | Entry | grid | calls | calls/round | kernel ms/round |")
    print("| --- | --- | --- | --- | --- | --- |")
    for (r, s, x, y), (c, ns) in rows:
        print(f"| {r} | {s} | [{x},{y}] | {c} | {c/t.rounds:.2f} | {ns/1e6/t.rounds:.6f} |")
    print("Eager gaps by following role (count, ms/round):")
    for r, (c, ns) in sorted(gap_by.items(), key=lambda kv_: -kv_[1][1]):
        print(f"- {r}: {c}, {ns/1e6/t.rounds:.6f}")
    print("Graph ids -> node kernels in window:", dict(sorted(graphs.items())))
    print()
