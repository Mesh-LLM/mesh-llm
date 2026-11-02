#!/usr/bin/env python3
"""Compare ptxas -v per-entry registers/stack/spills: HEAD log vs candidate log.

Fails (exit 1) on any added/removed entry or any new or larger stack frame or spill.
Register changes are listed, not failed.
"""
import re
import sys

FUNC = re.compile(r"Compiling entry function '([^']+)'")
STACK = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
REGS = re.compile(r"Used (\d+) registers")


def parse(path):
    out, name = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = FUNC.search(line)
        if m:
            name = m.group(1)
            out[name] = {"stack": 0, "spill": 0, "regs": None}
            continue
        if name is None:
            continue
        m = STACK.search(line)
        if m:
            out[name]["stack"] = int(m.group(1))
            out[name]["spill"] = int(m.group(2)) + int(m.group(3))
        m = REGS.search(line)
        if m:
            out[name]["regs"] = int(m.group(1))
    return out


head, cand = parse(sys.argv[1]), parse(sys.argv[2])
bad = []
print(f"entries head={len(head)} candidate={len(cand)}")
for name in sorted(set(head) ^ set(cand)):
    bad.append(f"entry set differs: {name}")
for name in sorted(set(head) & set(cand)):
    h, c = head[name], cand[name]
    if c["stack"] > h["stack"] or c["spill"] > h["spill"]:
        bad.append(f"NEW stack/spill {name}: head {h} candidate {c}")
    if h["regs"] != c["regs"]:
        print(f"regs {name}: {h['regs']} -> {c['regs']}")
spilling = sorted(n for n, v in cand.items() if v["spill"] or v["stack"])
print("candidate entries with stack or spill (same at HEAD unless listed as NEW):")
for name in spilling:
    print(f"  {name}: head {head.get(name)} candidate {cand[name]}")
for line in bad:
    print(line)
print("RESOURCE_COMPARE_FAIL" if bad else "RESOURCE_COMPARE_PASS")
sys.exit(1 if bad else 0)
