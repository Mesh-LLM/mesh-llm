#!/usr/bin/env python3
"""Compare Run vs Skip state-region digests in a qwen-prefill-boundary-check case receipt.

Usage: gdn-memcheck-cmp.py case-0000.json [--bytes REGION]
Prints, per boundary, which named regions differ between run and skip; with --bytes, loads the
region bytes for both sides from the state-bytes manifests and reports the differing byte span.
"""
import hashlib
import json
import os
import sys


def regs(t):
    return {r["range"]["name"]: r for r in t["regions"]}


def load(region):
    man = json.load(open(region["data"]["path"]))
    base = os.path.dirname(region["data"]["path"])
    return man, base


def main():
    path = sys.argv[1]
    want = sys.argv[sys.argv.index("--bytes") + 1] if "--bytes" in sys.argv else None
    d = json.load(open(path))
    print("error:", d.get("error"))
    pairs = list(zip(d["run"]["boundaries"], d["skip"]["boundaries"]))
    pairs.append(({"phase": "continuation", "first": "-", "rows": "-", "target": d["run"]["continuation"]["target"]},
                  {"target": d["skip"]["continuation"]["target"]}))
    for i, (x, y) in enumerate(pairs):
        ra, rb = regs(x["target"]), regs(y["target"])
        bad = [k for k in ra if ra[k]["data"]["sha256"] != rb.get(k, {"data": {"sha256": None}})["data"]["sha256"]]
        print(f"b{i} {x['phase']} first={x['first']} rows={x['rows']} regions={len(ra)} mismatched={len(bad)} {bad[:16]}")
        if want and want in bad:
            for side, r in (("run", ra[want]), ("skip", rb[want])):
                print("   ", side, json.dumps(r)[:400])
    ro = d["run"]["continuation"]
    so = d["skip"]["continuation"]
    print("ordinary ids equal:", ro["ordinary_ids"] == so["ordinary_ids"],
          "speculative ids equal:", ro["speculative_ids"] == so["speculative_ids"])


if __name__ == "__main__":
    main()
