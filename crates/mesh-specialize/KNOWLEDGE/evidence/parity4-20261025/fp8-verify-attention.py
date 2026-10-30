#!/usr/bin/env python3
"""CPU-only verify attention attribution from the audited node-level traces.

Usage: python3 fp8-verify-attention.py ours=TRACE.sqlite ninfer=TRACE.sqlite
Uses the decode windows and round counters of verify-attribution.py. Set
VERIFY_WINDOWS for the unmarked Rust trace. Output is JSON on stdout.
"""

from __future__ import annotations

import json
import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def main() -> None:
    """Select target verify entries, excluding draft/teacher by entry and geometry."""
    attribution = runpy.run_path(str(Path(__file__).with_name("verify-attribution.py")))
    results = []
    for arg in sys.argv[1:]:
        engine, filename = arg.split("=", 1)
        if engine not in ("ours", "ninfer"):
            raise SystemExit("expected ours=TRACE.sqlite or ninfer=TRACE.sqlite")
        path = Path(filename)
        trace = attribution["read_trace"](engine, path)
        entries = []
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(
                "SELECT s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,"
                "k.graphId,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON k.demangledName=s.id WHERE k.start>=? AND k.end<=? "
                "GROUP BY 1,2,3,4,5,6,7,8 ORDER BY 1,2,3,4,8",
                (trace.start, trace.end),
            )
            for name, gx, gy, gz, bx, by, bz, graph, calls, ns in rows:
                entry = name.split("<", 1)[0]
                ours = engine == "ours" and entry in (
                    "fp8_kv_verify_v2_kernel_position", "fp8_kv_verify_v2_merge",
                )
                ninfer = engine == "ninfer" and (
                    ("fp8_kv_grouped_mma_kernel" in entry
                     and "Fp8KvGroupedMmaSchedule<(int)5," in name)
                    or ("causal_natural_merge_kernel" in entry and gz == 5)
                )
                if not (ours or ninfer):
                    continue
                if not graph:
                    raise SystemExit(f"{engine}: expected graph-node verify entries")
                entries.append({
                    "name": name, "family": attribution["family"](name),
                    "grid": [gx, gy, gz], "block": [bx, by, bz], "graph": graph,
                    "calls": calls, "calls_per_round": calls / trace.rounds,
                    "ms": ns / 1e6, "ms_per_round": ns / 1e6 / trace.rounds,
                })
        partials = sum(e["calls"] for e in entries if "merge" not in e["name"])
        merges = sum(e["calls"] for e in entries if "merge" in e["name"])
        if partials != 16 * trace.rounds or merges != partials:
            raise SystemExit(f"{engine}: incomplete verify coverage: {partials=} {merges=}")
        results.append({
            "engine": engine, "trace": str(path), "rounds": trace.rounds,
            "window": [trace.start, trace.end], "entries": entries,
            "attention_ms_per_round": sum(e["ms_per_round"] for e in entries),
            "scope": "target verify partial plus merge; append, RoPE, draft and teacher excluded",
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
