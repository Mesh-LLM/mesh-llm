#!/usr/bin/env bash
# Post-ptxas checks of fp8ml-gates.sh against an existing RT/helper-fp8ml-gates (CPU only).
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-fp8ml
OUT=$RT/helper-fp8ml-gates
export PATH="/opt/cuda/bin:$PATH"
# Post-ptxas checks (also runnable alone as fp8ml-gates-post.sh on an existing OUT).
grep -q '\.entry fp8_gemm_tail_partial_producer(' "$OUT/prepared/transformed.ptx"
awk '/\.entry fp8_gemm_tail_partial_producer\(/{f=1} f&&/^\.maxn/{print} f&&/^\{/{exit}' \
    "$OUT/prepared/transformed.ptx" > "$OUT/producer-directives.txt"
grep -qx '.maxntid 288, 1, 1' "$OUT/producer-directives.txt"
grep -qx '.maxnreg 168' "$OUT/producer-directives.txt"
# Changed and new entries: zero stack, spill stores and spill loads.
awk '
    /Function properties for / {
        name=$NF
        selected=(name ~ /^fp8_gemm_tail_(partial|reduce|partial_producer)$/ ||
                  name ~ /^fp8_a8_prefill_tma_mxf8_t128r256(_pair)?$/)
    }
    selected && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    selected && /Used [0-9]+ registers/ { print name ": " $0 }
    END { if (count != 5 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
# Whole-module spill inventory against the control (HEAD) build of the same recipe.
awk '/Function properties for /{n=$NF} /bytes stack frame/ && ($5 != 0 || $9 != 0) {print n": "$0}' \
    "$OUT/ptxas.log" | sort > "$OUT/spills-fp8ml.txt"
awk '/Function properties for /{n=$NF} /bytes stack frame/ && ($5 != 0 || $9 != 0) {print n": "$0}' \
    "$RT/helper-splitk-gates/control-head/ptxas.log" | sort > "$OUT/spills-head.txt"
if diff "$OUT/spills-head.txt" "$OUT/spills-fp8ml.txt" > "$OUT/spills-diff.txt"; then
    echo CONTROL_SPILLS_IDENTICAL >> "$OUT/spills-diff.txt"
else
    # Pre-existing kv-grouped spill flips are allowed only for entries outside this change.
    if grep -E '^[<>] (fp8_gemm_tail|fp8_a8_prefill_tma_mxf8_t128r256)' "$OUT/spills-diff.txt"; then exit 1; fi
    echo CONTROL_SPILLS_DIFFER_OUTSIDE_CHANGE >> "$OUT/spills-diff.txt"
fi
# Consumer hot-loop census of the new entry vs the current entries (SASS).
for f in fp8_gemm_tail_partial_producer fp8_gemm_tail_partial fp8_a8_prefill_tma_mxf8_t128r256; do
    cuobjdump -sass -fun "$f" "$OUT/probes.cubin" > "$OUT/sass-$f.txt"
done
cp "$SRC/SOURCE_REVISION" "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin SOURCE_REVISION fp8ml.patch > SHA256SUMS)
printf 'FP8ML_GATES_PASS\n'
