#!/usr/bin/env python3
"""Byte-level Run/Skip/reference diff of one state region from qwen-prefill-boundary-check receipts.

Usage: gdn-memcheck-bytes.py CASE.json REGION BOUNDARY [REFERENCE_CASE.json]
Reconstructs the region bytes from state-bytes chunk files for run and skip (and the run side of a
reference receipt), interprets GDN recurrent state as f32 [heads, 128, 128], and reports how many
elements differ, which heads, and the max abs difference; plus which side matches the reference.
"""
import json
import os
import struct
import sys


def region(d, side, b, name):
    t = d[side]["boundaries"][b]["target"] if b != "cont" else d[side]["continuation"]["target"]
    return [x for x in t["regions"] if x["range"]["name"] == name][0]


def load(r):
    man = json.load(open(r["data"]["path"]))
    base = os.path.dirname(r["data"]["path"])
    out = bytearray()
    for c in man:
        out += open(os.path.join(base, c["sha256"] + "-chunk"), "rb").read()
    assert len(out) == r["data"]["bytes"], (len(out), r["data"]["bytes"])
    return bytes(out)


def f32(b):
    return struct.unpack(f"<{len(b)//4}f", b)


def diff(a, b, label):
    fa, fb = f32(a), f32(b)
    n = len(fa)
    per = 128 * 128
    heads = {}
    mx = 0.0
    cnt = 0
    for i in range(n):
        if fa[i] != fb[i]:
            cnt += 1
            h = i // per
            heads[h] = heads.get(h, 0) + 1
            d = abs(fa[i] - fb[i])
            if d == d and d > mx:
                mx = d
    print(f"{label}: elements={n} differing={cnt} heads_differing={len(heads)}/{n//per} max_abs={mx:.3e}")
    if heads:
        print("   per-head counts:", dict(sorted(heads.items())))


def main():
    case, name, b = sys.argv[1], sys.argv[2], sys.argv[3]
    b = int(b) if b != "cont" else b
    d = json.load(open(case))
    run = load(region(d, "run", b, name))
    skip = load(region(d, "skip", b, name))
    diff(run, skip, "run vs skip")
    if len(sys.argv) > 4:
        ref = load(region(json.load(open(sys.argv[4])), "run", b, name))
        diff(run, ref, "run vs reference")
        diff(skip, ref, "skip vs reference")


if __name__ == "__main__":
    main()
