#!/usr/bin/env bash
# Parent-only GPU0 run for readchain.patch. The helper never executes this.
# 1) compute-sanitizer initcheck on the qwen-prefill-boundary-check case that
#    reported 26 "Uninitialized access ... by cudaMemcpy source" errors in
#    gdn-glitch-repro-20261030 (prompt 2049, chunk 2048, capacity 40960, 16 outputs,
#    fresh, depth 4, BF16 KV), with graphs auto and off. FIXED must report 0 errors
#    and pass the case. HEAD runs once (graph auto) as the same-tree control.
# 2) qwen-model-bench BF16 MTP4 pg19-8k 256 outputs, 2 alternating HEAD/FIXED
#    pairs. Every pair must have identical generated IDs, rounds and per-round
#    acceptance.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-86400}" 9
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
FIXED=${FIXED_BUNDLE:-$RT/helper-readchain-gates}
HEAD=${HEAD_BUNDLE:-$RT/helper-readchain-head-bundle}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/usr/local/cuda/bin/compute-sanitizer
WIKI=$RT/inputs/wiki-32k.txt
PG19=$RT/inputs/pg19-8k.txt
mkdir "$OUT"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for b in "$FIXED" "$HEAD"; do (cd "$b" && sha256sum -c SHA256SUMS); done > "$OUT/bundle-check.txt"
sha256sum "$FIXED/xtask" "$FIXED/probes.ptx" "$HEAD/xtask" "$HEAD/probes.ptx" \
    "$WIKI" "$PG19" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 > "$OUT/device-before.txt"

initcheck() { # label bundle graph
    local label=$1 bundle=$2 graph=$3 dir=$OUT/$1 cases=$OUT/$1-cases.json rc=0
    jq -n --arg g "$graph" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,
        output_tokens:16,path:"fresh",depth:4,graph:$g,kv:"bf16",stop_tokens:[],
        failure:"none"}]' > "$cases"
    MESH_SPECIALIZE_DECODE_GRAPH=$graph MESH_SPECIALIZE_VERIFY_GRAPH=$graph \
        timeout --kill-after=30s 7200 "$SAN" --tool initcheck --error-exitcode 3 \
        "$bundle/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$WIKI" --ptx "$bundle/probes.ptx" --device 0 --cases "$cases" \
        --output "$dir" > "$dir.log" 2>&1 || rc=$?
    local errors passed
    errors=$(grep -oE "ERROR SUMMARY: [0-9]+" "$dir.log" | tail -1 | grep -oE "[0-9]+$" || echo "?")
    passed=$(jq -r '.all_passed' "$dir/case-0000.json" 2>/dev/null || echo "?")
    printf 'READCHAIN_INITCHECK %s graph=%s rc=%s errors=%s case_passed=%s read_chain_frames=%s\n' \
        "$label" "$graph" "$rc" "$errors" "$passed" "$(grep -c 'Model10read_chain' "$dir.log" || true)" \
        | tee -a "$OUT/summary.txt"
    if [[ $label == head-* ]]; then
        # Control: the unpatched bundle must still reproduce the read_chain finding.
        [[ $errors =~ ^[1-9][0-9]*$ ]] && grep -q 'Model10read_chain' "$dir.log"
    else
        [[ $rc == 0 && $errors == 0 && $passed == true ]]
    fi
}

initcheck fixed-initcheck-auto "$FIXED" auto
initcheck fixed-initcheck-off "$FIXED" off
initcheck head-initcheck-auto "$HEAD" auto

export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
export MESH_SPECIALIZE_KV_DTYPE=bf16
for pair in 0 1; do
    order=(head fixed)
    if (( pair % 2 )); then order=(fixed head); fi
    for arm in "${order[@]}"; do
        bundle=$HEAD
        [[ $arm == fixed ]] && bundle=$FIXED
        name="bench-$pair-$arm"
        timeout --kill-after=15s 1800 "$bundle/xtask" specialize qwen-model-bench \
            --artifact "$ART" --tokens "@$PG19" --output-tokens 256 --repetitions 1 \
            --ptx "$bundle/probes.ptx" --device 0 --output "$OUT/$name.json" \
            --capacity 40960 > "$OUT/$name.log" 2>&1
        jq -e '.completed == true and .execution.stream_forward.kv_dtype == "bf16" and
            (.repetitions[0].generated_token_ids | length) == 256 and
            .repetitions[0].prefill_input_tokens == 8192 and
            .repetitions[0].speculation.mode == "mtp4" and
            .repetitions[0].speculation.rounds > 0' "$OUT/$name.json" > /dev/null
        jq --arg arm "$arm" --argjson pair "$pair" '.repetitions[0] as $r | $r.speculation as $s |
            {pair:$pair, arm:$arm, rounds:$s.rounds, accepted:$s.accepted, drafted:$s.drafted,
             decode_ms_per_round:($r.decode_total_seconds * 1000 / $s.rounds),
             ids:$r.generated_token_ids}' \
            "$OUT/$name.json" > "$OUT/$name-summary.json"
    done
    jq -e -s '.[0].repetitions[0] as $a | .[1].repetitions[0] as $b |
        $a.generated_token_ids == $b.generated_token_ids and
        $a.speculation.rounds == $b.speculation.rounds and
        $a.speculation.accepted_per_round == $b.speculation.accepted_per_round' \
        "$OUT/bench-$pair-head.json" "$OUT/bench-$pair-fixed.json" > "$OUT/bench-$pair-identity.json"
    printf 'READCHAIN_BENCH_IDENTICAL pair=%s\n' "$pair" | tee -a "$OUT/summary.txt"
done
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'READCHAIN_RUN_PASS\n' | tee -a "$OUT/summary.txt"
