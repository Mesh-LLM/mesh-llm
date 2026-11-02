#!/usr/bin/env python3
"""First/last differing token rows of FP8 attention K/V regions (Run vs Skip) in a boundary receipt.

Usage: gdn-memcheck-rows.py CASE.json BOUNDARY [LAYER...]
FP8 KV codes are [capacity, kv_heads=4, 256] bytes -> 1024 bytes per token row; scales are FP16
[capacity, 4] -> 8 bytes per row. Prints, per differing attention region, the differing row span,
the differing row count and the differing kv heads, so the glitch row can be located.
"""
import json
import os
import sys

ROW_BYTES = {"k": 1024, "v": 1024, "k_scale": 8, "v_scale": 8}


def regions(t):
    return {r["range"]["name"]: r for r in t["regions"]}


def load(r):
    man = json.load(open(r["data"]["path"]))
    base = os.path.dirname(r["data"]["path"])
    return b"".join(open(os.path.join(base, c["sha256"] + "-chunk"), "rb").read() for c in man)


def main():
    d = json.load(open(sys.argv[1]))
    b = int(sys.argv[2])
    layers = set(sys.argv[3:])
    ra = regions(d["run"]["boundaries"][b]["target"])
    rb = regions(d["skip"]["boundaries"][b]["target"])
    past = d["run"]["boundaries"][b]["target"]["past"]
    for name in sorted(ra):
        if ".attention." not in name or ra[name]["data"]["sha256"] == rb[name]["data"]["sha256"]:
            continue
        layer, kind = name.split(".")[1], name.split(".")[-1]
        if layers and layer not in layers:
            continue
        rowb = ROW_BYTES[kind]
        x, y = load(ra[name]), load(rb[name])
        rows = sorted({i // rowb for i in range(min(len(x), past * rowb)) if x[i] != y[i]})
        heads = sorted({(i % rowb) // (rowb // 4) for i in range(min(len(x), past * rowb)) if x[i] != y[i]})
        print(f"{name}: past={past} differing_rows={len(rows)} first={rows[0] if rows else None} "
              f"last={rows[-1] if rows else None} kv_heads={heads}")


if __name__ == "__main__":
    main()
