#!/usr/bin/env bash
# CPU-only postprocessing and assembly, following inputs/headbundle2.sh.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$RT/helper-fp8vattn-gates
cp "$OUT/probes-raw.ptx" "$OUT/probes.ptx"
# Generated PTX only: preserve the two packaging caps in the supplied build recipe.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
"$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared" \
    > "$OUT/ptx-export.log" 2>&1
/opt/cuda/bin/ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" \
    -o "$OUT/probes.cubin" > "$OUT/ptxas.log" 2>&1
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin > SHA256SUMS)
printf 'FP8VATTN_PTXAS_PASS\n'
