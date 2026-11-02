#!/usr/bin/env bash
# Parent-only bundle-vs-bundle speed A/B of the FP8 prompt Q-code shared store (pattn-sts).
# Helpers must not execute this script. Adapted from RT/inputs/prefill-attn-run.sh.
#   base = RT/helper-pattn-auto-gates  (a774762e87 + prefill-attn-auto.patch, == 577b99011e vio)
#   new  = RT/helper-pattn-sts-gates   (577b99011e + pattn-sts.patch; gates: pattn-sts.md)
# MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO is UNSET in both arms (auto), so both run
# attention_prompt_fp8_mma_v3_k_rotated_vio; the only difference is the bundle. No BF16 arms.
# Default stack, MTP4, graphs auto, 256 outputs:
#   (1) 7 alternating base/new pairs, FP8 KV, pg19-8k;
#   (2) 2 alternating base/new pairs, FP8 KV, wiki-32k (capacity 40960).
# EXACT gate: identical IDs/rounds/accepted in every pair, and deterministic within each arm.
# Reports per-arm medians of prefill_seconds (ms) and paired new/base ratios.
# Run under a memory cap:
#   systemd-run --user --unit=parity-pattn-sts --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/pattn-sts-ab-20261031 \
#       bash $RT/inputs/pattn-sts-run.sh > $RT/tmp/pattn-sts-ab.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
declare -A BUNDLE=([base]=${BASE_BUNDLE:-$RT/helper-pattn-auto-gates} [new]=${NEW_BUNDLE:-$RT/helper-pattn-sts-gates})
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
VIO=attention_prompt_fp8_mma_v3_k_rotated_vio
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
for arm in base new; do
    (cd "${BUNDLE[$arm]}" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check-$arm.txt" 2>&1 \
        || { echo "PATTNSTS_FAIL bundle checksum $arm"; exit 1; }
    cp "${BUNDLE[$arm]}/SOURCE_REVISION" "$OUT/SOURCE_REVISION-$arm"
done
cmp -s "${BUNDLE[base]}/probes.ptx" "${BUNDLE[new]}/probes.ptx" \
    && { echo "PATTNSTS_FAIL bundles carry identical PTX"; exit 1; }
sha256sum "${BUNDLE[base]}/xtask" "${BUNDLE[base]}/probes.ptx" "${BUNDLE[new]}/xtask" \
    "${BUNDLE[new]}/probes.ptx" "$RT/inputs/pg19-8k.txt" "$RT/inputs/wiki-32k.txt" "$0" \
    > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done # VECTOR_IO stays UNSET (auto)
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
env | LC_ALL=C sort | grep -E '^MESH_SPECIALIZE_' > "$OUT/environment.txt"
nvidia-smi -i 0 > "$OUT/device-before.txt"

failed=0
run() { # name arm tokens prompt_tokens
    local name=$1 arm=$2 tokens=$3 expect=$4 rc=0 b=${BUNDLE[$2]}
    printf 'PATTNSTS_RUN_START %s\n' "$name"
    MESH_SPECIALIZE_KV_DTYPE=fp8 \
        timeout --kill-after=15s 2400 "$b/xtask" specialize qwen-model-bench \
        --artifact "$ART" --tokens "@$tokens" --output-tokens 256 --repetitions 1 \
        --ptx "$b/probes.ptx" --device 0 --output "$OUT/$name.json" --capacity 40960 \
        > "$OUT/$name.log" 2>&1 || rc=$?
    # Both arms: auto selection, vio applied, vio producer named.
    if ! jq -e --arg k "$VIO" --argjson n "$expect" '.completed == true and
        .configured_capacity == 40960 and (.repetitions|length)==1 and
        (.repetitions[0].generated_token_ids|length)==256 and
        .repetitions[0].prefill_input_tokens==$n and .repetitions[0].speculation.rounds>0 and
        .execution.stream_forward.prompt_attention.kv_fp8_prompt_mma as $m |
        $m.kernel == $k and $m.vector_io_selected == "auto" and $m.vector_io_applied == true' \
        "$OUT/$name.json" > /dev/null 2>&1 || (( rc != 0 )); then
        echo "PATTNSTS_RUN_FAIL $name rc=$rc"; failed=1; return
    fi
    jq -c --arg name "$name" --arg arm "$arm" '.repetitions[0] as $r |
        {name:$name, arm:$arm, prefill_ms:($r.prefill_seconds*1000),
         decode_ms_per_round:($r.decode_total_seconds*1000/$r.speculation.rounds),
         rounds:$r.speculation.rounds, accepted:$r.speculation.accepted,
         kernel:.execution.stream_forward.prompt_attention.kv_fp8_prompt_mma.kernel,
         vector_io_selected:.execution.stream_forward.prompt_attention.kv_fp8_prompt_mma.vector_io_selected,
         ids:$r.generated_token_ids}' "$OUT/$name.json" > "$OUT/$name-summary.json"
    jq -c 'del(.ids)' "$OUT/$name-summary.json" | tee -a "$OUT/runs.jsonl"
}
pairs() { # set tokens prompt_tokens count
    local set=$1 tokens=$2 n=$3 count=$4
    for ((pair = 0; pair < count; pair++)); do
        local order=(base new)
        if (( pair % 2 )); then order=(new base); fi
        for arm in "${order[@]}"; do run "$set-$pair-$arm" "$arm" "$tokens" "$n"; done
    done
}
pairs fp8-8k "$RT/inputs/pg19-8k.txt" 8192 7
pairs fp8-32k "$RT/inputs/wiki-32k.txt" 32767 2
nvidia-smi -i 0 > "$OUT/device-after.txt"

python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import glob, json, statistics, sys
out = sys.argv[1]
runs = {}
for path in glob.glob(f"{out}/*-summary.json"):
    r = json.load(open(path)); runs[r["name"]] = r
bad, report = [], {}
for s, count in (("fp8-8k", 7), ("fp8-32k", 2)):
    ratios, arms = [], {"base": [], "new": []}
    for p in range(count):
        a, b = runs.get(f"{s}-{p}-base"), runs.get(f"{s}-{p}-new")
        if not a or not b:
            bad.append(f"{s} pair {p} missing"); continue
        if (a["ids"], a["rounds"], a["accepted"]) != (b["ids"], b["rounds"], b["accepted"]):
            bad.append(f"{s} pair {p}: arms differ (EXACT requires identical IDs)")
        arms["base"].append(a["prefill_ms"]); arms["new"].append(b["prefill_ms"])
        ratios.append(b["prefill_ms"] / a["prefill_ms"])
    for arm in ("base", "new"):
        ids = {json.dumps(runs[f"{s}-{p}-{arm}"]["ids"]) for p in range(count) if f"{s}-{p}-{arm}" in runs}
        if len(ids) != 1:
            bad.append(f"{s} {arm}: not deterministic across pairs ({len(ids)} distinct)")
    if ratios:
        report[s] = {"pairs": len(ratios),
                     "prefill_ms_median_base": statistics.median(arms["base"]),
                     "prefill_ms_median_new": statistics.median(arms["new"]),
                     "paired_ratio_median_new_over_base": statistics.median(ratios),
                     "paired_ratios": ratios}
print(json.dumps(report, indent=1))
for line in bad: print("PATTNSTS_CHECK_FAIL", line)
json.dump({"report": report, "failures": bad}, open(f"{out}/summary.json", "w"), indent=1)
sys.exit(1 if bad else 0)
PY
(( ${PIPESTATUS[0]} == 0 )) || failed=1
if (( failed )); then echo "PATTNSTS_AB_FAIL evidence=$OUT"; exit 1; fi
echo "PATTNSTS_AB_PASS evidence=$OUT"
