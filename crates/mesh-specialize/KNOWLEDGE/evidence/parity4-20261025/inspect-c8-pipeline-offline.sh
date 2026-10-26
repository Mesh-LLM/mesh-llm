#!/usr/bin/env bash
# CPU-only CUDA assembler/disassembler; no driver context or GPU execution.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
PTX="$ROOT/fc-c8-pipeline-bundle/probes.ptx"
OUT="$ROOT/c8-pipeline-offline-20261026"
mkdir "$OUT"
printf '%s  %s\n' 2b62c6d84576aae946d1f6d6073a8ff379b1bcf91071328230035eccf0046a83 "$PTX" | sha256sum --check --status
sha256sum "$PTX" "$0" > "$OUT/inputs.sha256"
/opt/cuda/bin/ptxas --version > "$OUT/toolchain.txt"
for entry in native_mtp_q8_sliced_k_fc_c8 native_mtp_q8_sliced_k_fc_c8_pipeline; do
    /opt/cuda/bin/ptxas --gpu-name sm_120a --entry "$entry" --verbose "$PTX" \
        --output-file "$OUT/$entry.cubin" > "$OUT/$entry.ptxas.log" 2>&1
    /opt/cuda/bin/nvdisasm "$OUT/$entry.cubin" > "$OUT/$entry.sass"
    printf 'C8_OFFLINE_ENTRY_PASS entry=%s\n' "$entry"
done
sha256sum "$OUT"/*.cubin "$OUT"/*.sass "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'C8_PIPELINE_OFFLINE_COMPLETE gpu_executed=false\n'
