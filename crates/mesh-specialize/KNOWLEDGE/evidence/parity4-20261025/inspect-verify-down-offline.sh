#!/usr/bin/env bash
# CPU-only inspection of the exact projection-family comparison entries.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
PTX="$ROOT/down-family-bundle/probes.ptx"
OUT="$ROOT/down-family-offline-20261026"
mkdir "$OUT"
printf '%s  %s\n' 2b62c6d84576aae946d1f6d6073a8ff379b1bcf91071328230035eccf0046a83 "$PTX" | sha256sum --check --status
sha256sum "$PTX" "$0" > "$OUT/inputs.sha256"
/opt/cuda/bin/ptxas --version > "$OUT/toolchain.txt"
for entry in fp8_a16_simt_r1v16p_t2 fp8_a16_simt_r1v16p_t3 fp8_a16_simt_r1v16p_t4 fp8_a16_small_t_w8s2; do
    /opt/cuda/bin/ptxas --gpu-name sm_120a --entry "$entry" --verbose "$PTX" \
        --output-file "$OUT/$entry.cubin" > "$OUT/$entry.ptxas.log" 2>&1
    /opt/cuda/bin/nvdisasm "$OUT/$entry.cubin" > "$OUT/$entry.sass"
    printf 'VERIFY_DOWN_OFFLINE_ENTRY_PASS entry=%s\n' "$entry"
done
sha256sum "$OUT"/*.cubin "$OUT"/*.sass "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'VERIFY_DOWN_OFFLINE_COMPLETE gpu_executed=false\n'
