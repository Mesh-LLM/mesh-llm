#!/usr/bin/env bash
# Route-selection and repeatability checks, not a replacement for numerical quality.
set -euo pipefail
validate_report() {
    local scenario=$1 report=$2
    jq -se --arg scenario "$scenario" '
        length == 1 and (.[0] |
            (.repetitions | type == "array" and length == 2) and
            all(.repetitions[];
                .generated_token_ids | type == "array" and length == 4 and
                all(.[]; type == "number" and isfinite and . >= 0 and floor == .)) and
            .repetitions[0].generated_token_ids == .repetitions[1].generated_token_ids and
            (.execution.stream_forward | type == "object" and has("fp8_prefill_sliced")) and
            (if $scenario == "disabled" then
                .execution.stream_forward.fp8_prefill_sliced == null
             else
                .execution.stream_forward.fp8_prefill_sliced.selected.fp8_a16_sliced_t16_w4s1 |
                    type == "number" and isfinite and floor == . and . > 0
             end))
    ' "$report" > /dev/null
}
if [[ ${1:-} == --validate-report ]]; then
    [[ $# == 3 ]] || { printf 'usage: %s --validate-report scenario report\n' "$0" >&2; exit 2; }
    case "$2" in default|separate|verify_off|quant_off|legacy_norm|disabled) ;; *) exit 2 ;; esac
    validate_report "$2" "$3"
    exit
fi
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
BUNDLE="$ROOT/final-bundle-61d5e2a4f1"
RECEIPT=/data/parity4-evidence-20261025/final-parity-5e82392666/parity-run/receipts/bf16-off-2048/pair0-ours/measured.json
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
(cd "$BUNDLE"; sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums.log"
export CUDA_VISIBLE_DEVICES=0 TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for scenario in default separate verify_off quant_off legacy_norm disabled; do
    for rows in 6 8 9 10; do
        for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
        export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
        export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SPECULATION_STOP=none
        export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on
        case "$scenario" in
            default) ;;
            separate) export MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=separate ;;
            verify_off) export MESH_SPECIALIZE_VERIFY_FUSED_GDN=off ;;
            quant_off) export MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off ;;
            legacy_norm) export MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off MESH_SPECIALIZE_FUSED_NORM_FP8=on ;;
            disabled) export MESH_SPECIALIZE_FP8_PREFILL_SLICED=off ;;
        esac
        jq -r --argjson n "$rows" '.prompt_token_ids[:$n]|map(tostring)|join(",")' "$RECEIPT" > "$OUT/$scenario-$rows.tokens"
        env | LC_ALL=C sort | grep '^MESH_SPECIALIZE_' > "$OUT/$scenario-$rows.env"
        timeout --kill-after=15s 900 "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$OUT/$scenario-$rows.tokens" --output-tokens 4 --repetitions 2 \
            --ptx "$BUNDLE/probes.ptx" --device 0 \
            --output "$OUT/$scenario-$rows.json" --capacity 40960 > "$OUT/$scenario-$rows.log" 2>&1
        validate_report "$scenario" "$OUT/$scenario-$rows.json"
        printf 'GDN_PRODUCER_PASS scenario=%s rows=%s\n' "$scenario" "$rows"
    done
done
sha256sum "$0" "$OUT"/*.json "$OUT"/*.env "$OUT"/*.tokens > "$OUT/evidence.sha256"
printf 'GDN_PRODUCER_DONE\n'
