#!/usr/bin/env python3
"""Split two PTX files into top-level functions (.entry/.func, by name) and compare bytes.

A function starts at a line declaring `.entry NAME` or `.func ... NAME` at column 0
(optionally prefixed by `.visible`/`.weak`/`.extern`) and runs until the next such line
or a top-level global declaration. Text outside functions (header, globals) is compared
as one "preamble" chunk.
"""
import hashlib
import re
import sys

START = re.compile(r"^(?:\.(?:visible|weak|extern)\s+)*\.(entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)")


NORMALIZE = "--normalize" in sys.argv
LABEL = re.compile(r"BB\d+_")
ANON = re.compile(r"anon_\$_[0-9a-f]{32}_\$_")
DEPOT = re.compile(r"__local_depot\d+")
GLOBL = re.compile(r"^\s*// \.globl\s+(\S+)")


def norm(line):
    # Mask only module-wide ordinals that shift when a function is removed (block-label
    # function index, local-depot index) and the CGU hash in anonymous constant names;
    # every other byte must match.
    if not NORMALIZE:
        return line
    return DEPOT.sub("__local_depotF", ANON.sub("anon_$_H_$_", LABEL.sub("BBF_", line)))


def split(path):
    funcs, order, other = {}, [], []
    name = None
    with open(path, encoding="utf-8") as f:
        pending = []
        for line in map(norm, f):
            if GLOBL.match(line):
                # The `// .globl NAME` comment belongs to the function that follows it.
                pending.append(line)
                continue
            m = START.match(line)
            if not m and pending:
                (funcs[name] if name is not None else other).extend(pending)
                pending = []
            if m:
                name = f"{m.group(1)} {m.group(2)}"
                if name in funcs:
                    if line.rstrip().endswith(";"):
                        # forward declaration, keep with preamble
                        other.append(line)
                        name = None
                        continue
                    name = name + "#dup"
                funcs[name] = pending + [line]
                pending = []
                order.append(name)
                if line.rstrip().endswith(";"):
                    name = None
                continue
            if name is not None:
                funcs[name].append(line)
            else:
                other.append(line)
    return {k: "".join(v) for k, v in funcs.items()}, "".join(other)


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


args = [x for x in sys.argv[1:] if x != "--normalize"]
print(f"normalize={NORMALIZE}")
a, pa = split(args[0])
b, pb = split(args[1])
only_a = sorted(set(a) - set(b))
only_b = sorted(set(b) - set(a))
common = sorted(set(a) & set(b))
diff = [n for n in common if a[n] != b[n]]
print(f"functions base={len(a)} step5={len(b)} common={len(common)}")
print(f"only_in_base={only_a}")
print(f"only_in_step5={only_b}")
print(f"common_byte_different={diff}")
print(f"common_byte_identical={len(common) - len(diff)}/{len(common)}")
print(f"preamble_identical={pa == pb} base={h(pa)} step5={h(pb)}")
if pa != pb:
    import difflib
    sys.stdout.writelines(difflib.unified_diff(pa.splitlines(True), pb.splitlines(True), "base-preamble", "step5-preamble", n=1))
