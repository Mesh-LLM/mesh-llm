#!/usr/bin/env bash
# Parent-only GPU qualification of the vattn divergent-barrier fix.
# 1) operator gate, 2) sanitizer matrix (synccheck/racecheck/memcheck x graph auto/off),
# 3) three alternating pairs old-candidate vs fixed bundle, both MMA=on, BF16 MTP4
#    pg19-8k 256 outputs: generated IDs must be identical (unchanged arithmetic).
set -uo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OLD=$RT/helper-vattn-gates
NEW=${RUNTIME_BUNDLE:-$RT/helper-vattnfix-gates}
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/usr/local/cuda/bin/compute-sanitizer
sha256sum "$OLD/xtask" "$OLD/probes.ptx" "$NEW/xtask" "$NEW/probes.ptx" \
    "$RT/inputs/pg19-8k.txt" "$RT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"
failed=0

# 1) Operator gate on the fixed bundle (same as vattn-run.sh).
timeout --kill-after=15s 1800 "$NEW/xtask" specialize verify-attention-mma-check \
    --ptx "$NEW/probes.ptx" --device 0 --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
op_rc=$?
if (( op_rc == 0 )) && jq -e '.all_passed == true and
    ([.correctness[] | select(.rows == 5 and
      ((.past + .rows) == 512 or (.past + .rows) == 8192 or (.past + .rows) == 32767))] | length) == 3' \
    "$OUT/operator.json" > /dev/null; then
    echo "VATTNFIX_OPERATOR_PASS"
else
    echo "VATTNFIX_OPERATOR_FAIL rc=$op_rc"; exit 1
fi

# 2) Sanitizer matrix (same cases as RT/inputs/vattn-san.sh) on the fixed bundle.
for graph in auto off; do for tool in synccheck racecheck memcheck; do
    c=$OUT/san-$graph-$tool-cases.json
    jq -n --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:"bf16",stop_tokens:[],failure:"none"}]' > "$c"
    MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on timeout --kill-after=30s 7200 "$SAN" --tool "$tool" \
        --error-exitcode 3 "$NEW/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$NEW/probes.ptx" --device 0 --cases "$c" \
        --output "$OUT/san-$graph-$tool" > "$OUT/san-$graph-$tool.log" 2>&1
    rc=$?
    errs=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/san-$graph-$tool.log" | tail -1)
    haz=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/san-$graph-$tool.log" | tail -1)
    pass=$(jq -r '.passed // .all_passed // "?"' "$OUT/san-$graph-$tool/case-0000.json" 2>/dev/null)
    verdict=PASS
    if (( rc != 0 )) || [[ $errs != "ERROR SUMMARY: 0" ]] || [[ $pass != true ]]; then verdict=FAIL; failed=1; fi
    echo "VSAN $verdict graph=$graph tool=$tool rc=$rc case_passed=$pass $errs $haz" | tee -a "$OUT/san-summary.txt"
done; done

# 3) Old candidate vs fixed bundle, alternating, both MMA=on: IDs must be identical.
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_KV_DTYPE=bf16
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on
for pair in 0 1 2; do
    order=(old new)
    if (( pair % 2 )); then order=(new old); fi
    for arm in "${order[@]}"; do
        B=$OLD; [[ $arm == new ]] && B=$NEW
        printf 'VATTNFIX_PAIR_START pair=%s arm=%s\n' "$pair" "$arm"
        timeout --kill-after=15s 1800 "$B/xtask" specialize qwen-model-bench \
            --artifact "$ART" --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 256 \
            --repetitions 1 --ptx "$B/probes.ptx" --device 0 --output "$OUT/$pair-$arm.json" \
            --capacity 40960 > "$OUT/$pair-$arm.log" 2>&1
        if ! jq -e '.completed == true and
            (.repetitions[0].generated_token_ids | length) == 256 and
            .repetitions[0].speculation.rounds > 0 and
            ([.. | objects | .verify_attention_mma? | select(type == "object") |
                select(.selected == true)] | length) > 0' "$OUT/$pair-$arm.json" > /dev/null; then
            echo "VATTNFIX_PAIR_FAIL pair=$pair arm=$arm"; exit 1
        fi
        jq --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r |
            {pair:$pair, arm:$arm, kv:"bf16", rounds:$r.speculation.rounds,
             verify_ms_per_round:(1000 * $r.speculation.phase_seconds.verify / $r.speculation.rounds),
             wall_ms_per_round:(1000 * $r.decode_total_seconds / $r.speculation.rounds),
             generated_token_ids:$r.generated_token_ids,
             phase_seconds:$r.speculation.phase_seconds}' \
            "$OUT/$pair-$arm.json" > "$OUT/$pair-$arm.metrics.json"
        printf 'VATTNFIX_PAIR_PASS pair=%s arm=%s\n' "$pair" "$arm"
    done
done
jq -s '{ids_identical_old_vs_new:(map(.generated_token_ids) | unique | length == 1),
    arms:(group_by(.arm) | map({arm:.[0].arm,
        deterministic:(map(.generated_token_ids) | unique | length == 1),
        rounds:map(.rounds), verify_ms_per_round:map(.verify_ms_per_round),
        wall_ms_per_round:map(.wall_ms_per_round)}))}' \
    "$OUT/"[0-9]-*.metrics.json > "$OUT/summary.json"
cat "$OUT/summary.json"
if jq -e '.ids_identical_old_vs_new' "$OUT/summary.json" > /dev/null; then
    echo "VATTNFIX_IDS_IDENTICAL"
else
    echo "VATTNFIX_IDS_DIFFER"; failed=1
fi
nvidia-smi -i 0 > "$OUT/device-after.txt"
if (( failed )); then echo "VATTNFIX_FAIL evidence=$OUT"; exit 1; fi
echo "VATTNFIX_PASS evidence=$OUT"
# Not an NLL gate; verify-path NLL <= +0.1% remains mandatory before promotion.
