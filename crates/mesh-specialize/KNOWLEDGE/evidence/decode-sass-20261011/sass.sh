#!/usr/bin/env bash
# Decode-kernel SASS comparison: ours (v1, v2) against NInfer d44ab584.
# Run on Carrack. Needs ptxas, cuobjdump (CUDA toolkit), python3.
#
#   sass.sh [OUT_DIR]
#
# Environment:
#   PTX_SH         script that builds our PTX (default /tmp/ptx.sh); it must either print
#                  the PTX path as its last stdout line or leave a *.ptx under PTX_SEARCH.
#   PTX_FILE       use this PTX and skip PTX_SH.
#   PTX_SEARCH     directory searched for the newest *.ptx (default: repo target/).
#   NINFER_BUILD   NInfer build tree (default /home/ndizazzo/dev/oss/ninfer/build).
#   NINFER_PATTERN regex over NInfer SASS function names (see default below).
#   ARCH           ptxas target (default sm_120a).
#
# Output (OUT_DIR, default: this directory's out/):
#   ours.ptx, ours.cubin, ptxas-v.txt        our module and ptxas -v log
#   ours.sass, ninfer.sass                   cuobjdump -sass (ours; NInfer matches only)
#   ninfer-res-usage.txt                     cuobjdump -res-usage of the NInfer files
#   summary.tsv                              per-kernel registers, spills, instruction mix
#   diff.txt                                 ours v1 vs v2 vs NInfer, side by side
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
out="${1:-$here/out}"
arch="${ARCH:-sm_120a}"
ptx_sh="${PTX_SH:-/tmp/ptx.sh}"
ninfer_build="${NINFER_BUILD:-/home/ndizazzo/dev/oss/ninfer/build}"
ninfer_pattern="${NINFER_PATTERN:-swiglu.*(decode|a16)|gdn_conv|gdn_input|linear_add.*(decode|a16)|fp8_.*linear_add}"
ptx_search="${PTX_SEARCH:-$repo/target}"

mkdir -p "$out"

for tool in ptxas cuobjdump python3; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 1; }
done

# 1. Our PTX.
if [[ -n "${PTX_FILE:-}" ]]; then
  ptx="$PTX_FILE"
else
  [[ -x "$ptx_sh" ]] || { echo "PTX_SH not executable: $ptx_sh (set PTX_FILE instead)" >&2; exit 1; }
  built="$("$ptx_sh" | tail -n 1 || true)"
  if [[ -f "$built" && "$built" == *.ptx ]]; then
    ptx="$built"
  else
    ptx="$(find "$ptx_search" -name '*.ptx' -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)"
  fi
fi
[[ -f "$ptx" ]] || { echo "no PTX found" >&2; exit 1; }
cp "$ptx" "$out/ours.ptx"
echo "PTX: $ptx ($(sha256sum "$out/ours.ptx" | cut -c1-16))"

# 2. ptxas -v (per-kernel registers and spills) and the cubin.
ptxas -arch="$arch" -v "$out/ours.ptx" -o "$out/ours.cubin" 2> "$out/ptxas-v.txt"
cuobjdump -sass "$out/ours.cubin" > "$out/ours.sass"

# 3. NInfer binaries and libraries: every ELF/fatbin under the build tree.
: > "$out/ninfer.sass"
: > "$out/ninfer-res-usage.txt"
while IFS= read -r file; do
  if cuobjdump -sass -arch "$arch" "$file" >> "$out/ninfer.sass" 2>/dev/null; then
    cuobjdump -res-usage -arch "$arch" "$file" >> "$out/ninfer-res-usage.txt" 2>/dev/null || true
  fi
done < <(find "$ninfer_build" -type f \( -perm -u+x -o -name '*.so*' -o -name '*.a' -o -name '*.cubin' -o -name '*.fatbin' \) 2>/dev/null)
[[ -s "$out/ninfer.sass" ]] || echo "warning: no NInfer SASS extracted from $ninfer_build" >&2

# 4. Summary and diff.
OUT="$out" NINFER_PATTERN="$ninfer_pattern" python3 - <<'PY'
import os, re, collections

out = os.environ["OUT"]
pattern = re.compile(os.environ["NINFER_PATTERN"])
ours_names = re.compile(
    r"^(nvfp4_swiglu_a16_act|fp8_a16_gdn_conv_decode|fp8_a16_linear_add_decode)(_v2)?$")


def functions(path):
    name, body = None, []
    with open(path, errors="replace") as handle:
        for line in handle:
            match = re.match(r"\s*Function\s*:\s*(\S+)", line)
            if match:
                if name:
                    yield name, body
                name, body = match.group(1), []
            elif name:
                body.append(line)
    if name:
        yield name, body


def mix(body):
    ops = []
    for line in body:
        match = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.:]*)(.*?);", line)
        if match:
            ops.append((match.group(1), match.group(2)))
    count = collections.Counter()
    for op, rest in ops:
        base = op.split(".")[0]
        if base in ("LDG", "LD"):
            width = "128" if ".128" in op else "64" if ".64" in op else "32"
            count["ldg_" + width] += 1
            for flag in ("CONSTANT", "EF", "LU", "EL", "STRONG", "SYS"):
                if "." + flag in op:
                    count["ldg_" + flag.lower()] += 1
            if "L1::" in op or "NA" in op.split("."):
                count["ldg_no_alloc"] += 1
        elif base == "LDS":
            count["lds"] += 1
        elif base == "LDC":
            count["ldc"] += 1
        elif base == "STG":
            count["stg"] += 1
        elif base in ("HMMA", "QMMA", "OMMA", "IMMA"):
            count[base.lower()] += 1
        elif base in ("FFMA", "FFMA2"):
            count["ffma"] += 1
        elif base in ("FADD", "FMUL"):
            count[base.lower()] += 1
        elif base in ("IMAD", "IADD3", "LEA", "LOP3", "SHF", "PRMT", "MOV"):
            count["addr_int_" + base.lower()] += 1
        elif base == "SHFL":
            count["shfl"] += 1
        elif base in ("F2FP", "HADD2", "HFMA2", "F2F", "I2F", "FRND"):
            count["cvt_" + base.lower()] += 1
        elif base == "BRA":
            count["bra"] += 1
        elif base in ("BAR", "WARPSYNC"):
            count["sync"] += 1
        elif base == "DFMA" or base == "DMUL" or base == "DADD":
            count["fp64"] += 1
    wide_imad = sum(1 for op, rest in ops if op.startswith("IMAD") and ".WIDE" in op)
    count["imad_wide"] = wide_imad
    count["instructions"] = len(ops)
    # Loads before first FFMA: batching ahead of the arithmetic.
    first_ffma = next((i for i, (op, _) in enumerate(ops) if op.startswith("FFMA")), len(ops))
    count["ldg_before_first_ffma"] = sum(1 for op, _ in ops[:first_ffma] if op.startswith("LDG"))
    # Backward branches approximate loop count; a fully unrolled kernel has none.
    count["backward_bra"] = 0
    addr = {}
    for line in body:
        match = re.match(r"\s*/\*([0-9a-f]+)\*/\s+(?:@!?U?P\w+\s+)?BRA\s+(?:`\()?\.?L?_?x?(\w*)", line)
        if match:
            count["bra_total"] += 1
    return count


def ptxas_stats(path):
    stats, name = {}, None
    with open(path, errors="replace") as handle:
        for line in handle:
            match = re.search(r"Compiling entry function '([^']+)'", line)
            if match:
                name = match.group(1)
                stats[name] = {}
                continue
            if not name:
                continue
            match = re.search(r"Used (\d+) registers", line)
            if match:
                stats[name]["regs"] = int(match.group(1))
            match = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if match:
                stats[name]["spill_st"], stats[name]["spill_ld"] = int(match.group(1)), int(match.group(2))
            match = re.search(r"(\d+) bytes stack frame", line)
            if match:
                stats[name]["stack"] = int(match.group(1))
    return stats


def res_usage(path):
    stats, name = {}, None
    with open(path, errors="replace") as handle:
        for line in handle:
            match = re.match(r"\s*Function\s+(\S+):", line)
            if match:
                name = match.group(1)
                continue
            if name:
                reg = re.search(r"REG:(\d+)", line)
                if reg:
                    stats[name] = {
                        "regs": int(reg.group(1)),
                        "stack": int((re.search(r"STACK:(\d+)", line) or [0, 0])[1]),
                        "shared": int((re.search(r"SHARED:(\d+)", line) or [0, 0])[1]),
                    }
    return stats


rows = []
ptxas = ptxas_stats(os.path.join(out, "ptxas-v.txt"))
for name, body in functions(os.path.join(out, "ours.sass")):
    if not ours_names.match(name):
        continue
    entry = mix(body)
    entry.update({f"ptxas_{k}": v for k, v in ptxas.get(name, {}).items()})
    rows.append(("ours", name, entry))

ninfer_res = res_usage(os.path.join(out, "ninfer-res-usage.txt"))
seen = set()
for name, body in functions(os.path.join(out, "ninfer.sass")):
    if not pattern.search(name) or name in seen:
        continue
    seen.add(name)
    entry = mix(body)
    entry.update({f"res_{k}": v for k, v in ninfer_res.get(name, {}).items()})
    rows.append(("ninfer", name, entry))

columns = [
    "instructions", "ptxas_regs", "ptxas_spill_st", "ptxas_spill_ld", "res_regs", "res_stack",
    "ldg_128", "ldg_64", "ldg_32", "ldg_constant", "ldg_ef", "ldg_lu", "ldg_el", "ldg_no_alloc",
    "ldg_before_first_ffma", "lds", "ldc", "stg", "hmma", "qmma", "ffma", "fadd", "fmul",
    "shfl", "cvt_f2fp", "cvt_hadd2", "cvt_hfma2", "cvt_f2f", "fp64",
    "imad_wide", "addr_int_imad", "addr_int_iadd3", "addr_int_lea", "addr_int_lop3",
    "addr_int_shf", "addr_int_prmt", "addr_int_mov", "bra", "sync",
]
with open(os.path.join(out, "summary.tsv"), "w") as handle:
    handle.write("source\tkernel\t" + "\t".join(columns) + "\n")
    for source, name, entry in rows:
        handle.write(source + "\t" + name[:90] + "\t" + "\t".join(str(entry.get(c, 0)) for c in columns) + "\n")

# Diff: v1 vs v2 for each of our kernels, then each NInfer match.
pairs = {}
for source, name, entry in rows:
    if source == "ours":
        pairs.setdefault(name.removesuffix("_v2"), {})["v2" if name.endswith("_v2") else "v1"] = entry
with open(os.path.join(out, "diff.txt"), "w") as handle:
    for base, variants in sorted(pairs.items()):
        handle.write(f"== {base}\n")
        handle.write(f"{'metric':26}{'v1':>10}{'v2':>10}{'delta':>10}\n")
        v1, v2 = variants.get("v1", {}), variants.get("v2", {})
        for column in columns:
            a, b = v1.get(column, 0), v2.get(column, 0)
            if a or b:
                handle.write(f"{column:26}{a:>10}{b:>10}{b - a:>+10}\n")
        handle.write("\n")
    handle.write("== NInfer matches (see summary.tsv for all columns)\n")
    for source, name, entry in rows:
        if source == "ninfer":
            nonzero = {c: entry.get(c, 0) for c in columns if entry.get(c, 0)}
            handle.write(f"{name[:120]}\n  {nonzero}\n")
print(open(os.path.join(out, "diff.txt")).read())
print("wrote", os.path.join(out, "summary.tsv"))
PY

echo "Done. Review $out/diff.txt and $out/summary.tsv."
echo "Pair each NInfer row with ours by op: SwiGLU A16 <-> swiglu decode; GDN input+conv <-> gdn_conv_fused;"
echo "linear+add A16 <-> fp8 linear_add decode. Compare ldg_128/ldg_constant/ldg_ef, ldg_before_first_ffma,"
echo "imad_wide + addr_int_* (address arithmetic), bra (unroll) and ptxas regs/spills."
