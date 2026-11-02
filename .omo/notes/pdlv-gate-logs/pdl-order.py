#!/usr/bin/env python3
"""Order audit of griddepcontrol in emitted PTX for every PDL-eligible entry.

argv: probes.ptx pdl.rs. Entry lists are parsed from pdl.rs (ENTRIES, VERIFY_ENTRIES).
For each entry: wait/trigger counts, global memory ops before the first wait, and
whether every trigger is followed by straight-line code with no global store before
`ret` (LLVM may place the shared exit block early and branch back to it, so linear
"trigger after last store" order is not required; no instruction runs after a trigger
except that tail, so no store can follow it on any path).
Verify entries must have zero global ops before the wait. Draft entries keep the
pdl.patch exceptions (Q8 weight cp.async, Q4 row-map/code/scale reads).
"""
import re
import sys

ptx = open(sys.argv[1]).read()
src = open(sys.argv[2]).read()


def names(const):
    body = re.search(const + r": &\[&str\] = &\[(.*?)\];", src, re.S).group(1)
    return re.findall(r'"([a-z0-9_]+)"', body)


draft, verify = names("ENTRIES"), names("VERIFY_ENTRIES")
bodies = {}
for chunk in ptx.split(".entry ")[1:]:
    bodies[re.split(r"[(\s]", chunk, maxsplit=1)[0]] = chunk
mem = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?(ld\.(?!param|shared|local|const)[\w.]*|cp\.async\.(?!wait|commit)[\w.]*"
    r"|atom\.(?!shared)[\w.]*|red\.(?!shared)[\w.]*|st\.(?!shared|local|param)[\w.]*"
    r"|griddepcontrol\.\w+)",
    re.M,
)
store = re.compile(r"^\s*(?:@!?%p\d+\s+)?(?:st\.(?!shared|local|param)|atom\.(?!shared)|red\.(?!shared))", re.M)
branch = re.compile(r"^\s*(?:@!?%p\d+\s+)?bra", re.M)


def tail_is_store_free(tail):
    """Code after a trigger up to its `ret` has no branch or global store (labels allowed)."""
    end = tail.find("ret;")
    if end < 0:
        return False
    segment = tail[:end]
    return not store.search(segment) and not branch.search(segment)


fail = []
for group, entries in (("draft", draft), ("verify", verify)):
    for e in entries:
        b = bodies.get(e)
        if b is None:
            fail.append(f"{e} missing from PTX")
            continue
        ops = [m.group(1) for m in mem.finditer(b)]
        nw = ops.count("griddepcontrol.wait")
        nt = ops.count("griddepcontrol.launch_dependents")
        first = ops.index("griddepcontrol.wait") if nw else len(ops)
        pre = sorted(set(ops[:first]))
        after = nt > 0 and all(tail_is_store_free(t) for t in b.split("griddepcontrol.launch_dependents;")[1:])
        print(f"[{group}] {e}: waits={nw} triggers={nt} pre_wait_global={pre} triggers_end_in_store_free_ret={after}")
        if nw < 1 or nt < 1 or not after:
            fail.append(f"{e}: wait/trigger missing or trigger before a store")
        if group == "verify" and pre:
            fail.append(f"{e}: global access before wait {pre}")
print("PDL_ORDER_FAIL\n" + "\n".join(fail) if fail else "PDL_ORDER_PASS")
sys.exit(1 if fail else 0)
