#!/usr/bin/env bash
# Parent-only GPU0 script. Reproduces the mtpfc auto-memcheck boundary failure
# with the MTP draft FC MMA OFF, to show the failure is not an mtpfc defect.
# Same case as inputs/mtpfc-san.sh (2049 prompt, 2048 chunk, fresh, depth 4,
# BF16 KV, graph=auto), repeated under memcheck in interleaved arms:
#   fc-mma  : helper-mtpfc-gates bundle, MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=mma
#   fc-off  : helper-mtpfc-gates bundle, FC selector unset (default window/C8)
#   vattn   : helper-vattn-gates bundle (no MMA FC entry), FC selector unset
# Then initcheck on fc-mma and fc-off, and racecheck restricted to the
# layer-body kernels that diverged (GDN chunk kernels; FP8 A8 prefill GEMMs).
# Each trial is classified by its target boundary-0 digests (computed before
# any draft work) against the reference digests every passing run produced.
set -uo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
MTPFC=$RT/helper-mtpfc-gates
VATTN=$RT/helper-vattn-gates
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
mkdir "$OUT" || exit 2
REPS=${REPS:-4}
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/usr/local/cuda/bin/compute-sanitizer
TOKENS=$RT/inputs/wiki-32k.txt
# Reference boundary-0 digests (hidden rows 0..2047, layers.62.gdn.recurrent),
# identical in all 15 passing trials of mtpfc-san-20261030 and vattnfix3-20261030.
REF_HIDDEN=dc7b473d88c9
REF_L62=3c354aedf9b1
sha256sum "$MTPFC/xtask" "$MTPFC/probes.ptx" "$VATTN/xtask" "$VATTN/probes.ptx" \
    "$TOKENS" "$0" > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"
CASES=$OUT/cases.json
jq -n '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:"auto",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$CASES"

classify() { # dir -> one line per trial
    local d=$1
    for p in run skip; do
        jq -r --arg p "$p" --arg h "$REF_HIDDEN" --arg l "$REF_L62" '
          .[$p].boundaries[0] as $b
          | ($b.target.regions | map({(.range.name): .data.sha256[0:12]}) | add) as $r
          | ($b.hidden.sha256[0:12]) as $hid
          | "\($p) b0_hidden=\($hid) b0_L62=\($r["layers.62.gdn.recurrent"]) b0_reference=\(($hid == $h) and ($r["layers.62.gdn.recurrent"] == $l))"' \
          "$d/case-0000.json" 2>/dev/null || echo "$p unreadable"
    done | paste -sd' '
}

run_case() { # label bundle fc tool [sanitizer filters...]
    local label=$1 bundle=$2 fc=$3 tool=$4; shift 4
    local dir=$OUT/$label
    (
        if [[ $fc == mma ]]; then export MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=mma; fi
        timeout --kill-after=30s 7200 "$SAN" --tool "$tool" "$@" --error-exitcode 3 \
            "$bundle/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
            --tokens "@$TOKENS" --ptx "$bundle/probes.ptx" --device 0 --cases "$CASES" \
            --output "$dir" > "$dir.log" 2>&1
    )
    local rc=$?
    local errs pass mma
    errs=$(grep -oE "(ERROR|RACECHECK) SUMMARY: [0-9]+" "$dir.log" | tail -1)
    pass=$(jq -r '.all_passed' "$dir/case-0000.json" 2>/dev/null || echo "?")
    mma=$(jq -r '.error // "none"' "$dir/case-0000.json" 2>/dev/null || echo "?")
    echo "REPRO $label tool=$tool fc=$fc rc=$rc case_passed=$pass $errs error=\"$mma\" $(classify "$dir")" \
        | tee -a "$OUT/summary.txt"
}

# 1) Interleaved memcheck repetitions; the arm order rotates every repetition.
arms=(fc-mma fc-off vattn)
for ((rep = 0; rep < REPS; rep++)); do
    for ((i = 0; i < 3; i++)); do
        arm=${arms[(rep + i) % 3]}
        case $arm in
            fc-mma) run_case "memcheck-$rep-fc-mma" "$MTPFC" mma memcheck ;;
            fc-off) run_case "memcheck-$rep-fc-off" "$MTPFC" off memcheck ;;
            vattn) run_case "memcheck-$rep-vattn" "$VATTN" off memcheck ;;
        esac
    done
done

# 2) initcheck (uninitialized global reads) with the MMA FC on and off.
run_case initcheck-fc-mma "$MTPFC" mma initcheck
run_case initcheck-fc-off "$MTPFC" off initcheck

# 3) racecheck on the diverging layer-body kernels. Whole-model racecheck exceeds
#    host memory (vattnfix-run2.sh note), so it is restricted by kernel name.
run_case racecheck-gdn-fc-mma "$MTPFC" mma racecheck --kernel-name kns=gdn_
run_case racecheck-fp8a8-fc-mma "$MTPFC" mma racecheck --kernel-name kns=fp8_a8_

nvidia-smi -i 0 > "$OUT/device-after.txt"
dev=$(grep -c "b0_reference=false" "$OUT/summary.txt")
dev_off=$(grep -E "^REPRO [^ ]*-(fc-off|vattn) " "$OUT/summary.txt" | grep -c "b0_reference=false")
echo "REPRO_DONE boundary0_deviations_total=$dev with_mtp_fc_off=$dev_off" | tee -a "$OUT/summary.txt"
