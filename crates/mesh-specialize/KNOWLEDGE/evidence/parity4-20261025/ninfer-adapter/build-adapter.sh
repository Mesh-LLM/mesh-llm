#!/usr/bin/env bash
set -euo pipefail
PIN=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
HEAD=2c94555b8a74c3feff25df8a50b767c22961e559
B=$PIN/build/rtx5090-dev
OWN=${NINFER_ADAPTER_OUTPUT_DIR:-/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/ninfer-adapter-20261026}
HERE=$(cd "$(dirname "$0")" && pwd -P)
[[ $(git -C "$PIN" rev-parse HEAD) == "$HEAD" ]]
[[ -z $(git -C "$PIN" status --porcelain) ]]
mkdir -p "$OWN"
cp "$HERE/ninfer_parity_adapter.cpp" "$OWN/"
python3 - "$B" "$OWN" <<'PY'
import json, re, shlex, sys
build, own = sys.argv[1], sys.argv[2]
entry = [e for e in json.load(open(f"{build}/compile_commands.json")) if e["file"].endswith("bench/inference/ninfer_bench.cpp")]
assert len(entry) == 1
args = shlex.split(entry[0]["command"])
flags, i = [], 0
while i < len(args):
    a = args[i]
    if a in ("-isystem", "-I") and i + 1 < len(args):
        flags += [a, args[i + 1]]; i += 2; continue
    if a.startswith(("-I", "-isystem", "-D", "-std=")):
        flags.append(a)
    i += 1
open(f"{own}/compile.flags", "w").write("\n".join(flags) + "\n")
text = open(f"{build}/build.ninja").read()
block = re.search(r"build bench/ninfer_bench: .*?\n(?:  .*\n)+", text)
libs = re.search(r"  LINK_LIBRARIES = (.*)", block.group(0)).group(1)
open(f"{own}/link.libs", "w").write(libs + "\n")
PY
cd "$B"
mapfile -t FLAGS < "$OWN/compile.flags"
c++ -std=c++20 -O2 "${FLAGS[@]}" -c "$OWN/ninfer_parity_adapter.cpp" -o "$OWN/ninfer_parity_adapter.o"
eval "c++ -O2 \"$OWN/ninfer_parity_adapter.o\" -o \"$OWN/ninfer_parity_adapter\" $(sed 's/\$\$/$/g' "$OWN/link.libs")"
(cd "$OWN" && sha256sum ninfer_parity_adapter ninfer_parity_adapter.cpp compile.flags link.libs > SHA256SUMS)
[[ -z $(git -C "$PIN" status --porcelain) ]]
printf 'NINFER_ADAPTER_BUILD_OK %s\n' "$(sha256sum "$OWN/ninfer_parity_adapter" | cut -d' ' -f1)"
