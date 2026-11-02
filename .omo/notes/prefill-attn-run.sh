#!/usr/bin/env bash
# Parent-only speed A/B of MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO (EXACT vs v3: identical IDs
# required in every pair). Helpers must not execute this script.
# Bundle: RT/helper-pattn-gates = a8f0018ee2 + prefill-attn.patch (gates: prefill-attn.md).
# Modeled on RT/inputs/mtpatt-run.sh. Default stack, MTP4, graphs auto, 256 outputs:
#   (1) 7 alternating off/on pairs, FP8 KV, pg19-8k (the candidate's target);
#   (2) 7 alternating off/on pairs, BF16 KV, pg19-8k (control: the flag must not apply,
#       arms must be identical; it only guards against selector side effects);
#   (3) one alternating off/on/on/off set, FP8 KV, wiki-32k, capacity 40960.
# Reports per-arm medians of prefill_seconds (ms) and paired on/off ratios.
# Run under a memory cap:
#   systemd-run --user --unit=parity-pattn --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/prefill-attn-ab-20261031 \
#       bash $RT/inputs/prefill-attn-run.sh > $RT/tmp/prefill-attn-ab.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pattn-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "PATTN_FAIL bundle checksum"; exit 1; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" "$RT/inputs/wiki-32k.txt" \
    "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
nvidia-smi -i 0 > "$OUT/device-before.txt"

failed=0
run() { # name kv arm tokens prompt_tokens
    local name=$1 kv=$2 arm=$3 tokens=$4 expect=$5 rc=0
    printf 'PATTN_RUN_START %s\n' "$name"
    MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=$arm \
        timeout --kill-after=15s 2400 "$BUNDLE/xtask" specialize qwen-model-bench \
        --artifact "$ART" --tokens "@$tokens" --output-tokens 256 --repetitions 1 \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$name.json" --capacity 40960 \
        > "$OUT/$name.log" 2>&1 || rc=$?
    # FP8: the report must name the selected producer. BF16: the FP8 prompt block is absent
    # or unselected; vector_io_selected is recorded whatever it says.
    if ! jq -e --arg kv "$kv" --arg arm "$arm" --argjson n "$expect" '.completed == true and
        .configured_capacity == 40960 and (.repetitions|length)==1 and
        (.repetitions[0].generated_token_ids|length)==256 and
        .repetitions[0].prefill_input_tokens==$n and .repetitions[0].speculation.rounds>0 and
        (if $kv == "fp8" then
            .execution.stream_forward.prompt_attention.kv_fp8_prompt_mma.kernel ==
            (if $arm == "on" then "attention_prompt_fp8_mma_v3_k_rotated_vio"
             else "attention_prompt_fp8_mma_v3_k_rotated" end)
         else true end)' "$OUT/$name.json" > /dev/null 2>&1 || (( rc != 0 )); then
        echo "PATTN_RUN_FAIL $name rc=$rc"; failed=1; return
    fi
    jq -c --arg name "$name" --arg kv "$kv" --arg arm "$arm" '.repetitions[0] as $r |
        {name:$name, kv:$kv, arm:$arm, prefill_ms:($r.prefill_seconds*1000),
         decode_ms_per_round:($r.decode_total_seconds*1000/$r.speculation.rounds),
         rounds:$r.speculation.rounds, accepted:$r.speculation.accepted,
         kernel:.execution.stream_forward.prompt_attention.kv_fp8_prompt_mma.kernel,
         vector_io_selected:.execution.stream_forward.prompt_attention.kv_fp8_prompt_mma.vector_io_selected,
         ids:$r.generated_token_ids}' "$OUT/$name.json" > "$OUT/$name-summary.json"
    jq -c 'del(.ids)' "$OUT/$name-summary.json" | tee -a "$OUT/runs.jsonl"
}
pairs() { # set kv tokens prompt_tokens count
    local set=$1 kv=$2 tokens=$3 n=$4 count=$5
    for ((pair = 0; pair < count; pair++)); do
        local order=(off on)
        if (( pair % 2 )); then order=(on off); fi
        for arm in "${order[@]}"; do run "$set-$pair-$arm" "$kv" "$arm" "$tokens" "$n"; done
    done
}
pairs fp8-8k fp8 "$RT/inputs/pg19-8k.txt" 8192 7
pairs bf16-8k bf16 "$RT/inputs/pg19-8k.txt" 8192 7
pairs fp8-32k fp8 "$RT/inputs/wiki-32k.txt" 32767 2
nvidia-smi -i 0 > "$OUT/device-after.txt"

# EXACT gate: every pair identical IDs/rounds/accepted; within-arm determinism.
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import glob, json, os, statistics, sys
out = sys.argv[1]
runs = {}
for path in glob.glob(f"{out}/*-summary.json"):
    r = json.load(open(path)); runs[r["name"]] = r
bad = []
report = {}
for s in ("fp8-8k", "bf16-8k", "fp8-32k"):
    count = 7 if s.endswith("8k") else 2
    ratios, arms = [], {"off": [], "on": []}
    for p in range(count):
        a, b = runs.get(f"{s}-{p}-off"), runs.get(f"{s}-{p}-on")
        if not a or not b:
            bad.append(f"{s} pair {p} missing"); continue
        if (a["ids"], a["rounds"], a["accepted"]) != (b["ids"], b["rounds"], b["accepted"]):
            bad.append(f"{s} pair {p}: arms differ (EXACT requires identical IDs)")
        arms["off"].append(a["prefill_ms"]); arms["on"].append(b["prefill_ms"])
        ratios.append(b["prefill_ms"] / a["prefill_ms"])
    for arm in ("off", "on"):
        ids = {json.dumps(runs[f"{s}-{p}-{arm}"]["ids"]) for p in range(count) if f"{s}-{p}-{arm}" in runs}
        if len(ids) != 1:
            bad.append(f"{s} {arm}: not deterministic across pairs ({len(ids)} distinct)")
    if ratios:
        report[s] = {"pairs": len(ratios),
                     "prefill_ms_median_off": statistics.median(arms["off"]),
                     "prefill_ms_median_on": statistics.median(arms["on"]),
                     "paired_ratio_median_on_over_off": statistics.median(ratios),
                     "paired_ratios": ratios}
print(json.dumps(report, indent=1))
for line in bad: print("PATTN_CHECK_FAIL", line)
json.dump({"report": report, "failures": bad}, open(f"{out}/summary.json", "w"), indent=1)
sys.exit(1 if bad else 0)
PY
(( $? == 0 )) || failed=1
if (( failed )); then echo "PATTN_AB_FAIL evidence=$OUT"; exit 1; fi
echo "PATTN_AB_PASS evidence=$OUT"
