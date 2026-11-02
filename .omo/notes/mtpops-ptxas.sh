#!/usr/bin/env bash
# Generated PTX packaging from inputs/headbundle2.sh; CPU-only assembler.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$RT/helper-mtpops-gates
cp "$OUT/probes-raw.ptx" "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
"$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared" > "$OUT/ptx-export.log" 2>&1
/opt/cuda/bin/ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin" > "$OUT/ptxas.log" 2>&1
awk '
    /Function properties for / {
        name=$NF
        selected=(name ~ /^(mtp_(embedding|residual)_norm_wide|attention_split_fine_bf16_mma(_position)?|fp8_kv_verify_v2_merge)$/)
    }
    selected && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    END { if (count != 5 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin > SHA256SUMS)
printf 'MTPOPS_PTXAS_PASS\n'
