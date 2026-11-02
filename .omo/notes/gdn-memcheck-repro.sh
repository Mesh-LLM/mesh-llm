#!/usr/bin/env bash
# Parent-only GPU0 script (helpers must not run it). Discriminates the memcheck-only
# Run-vs-Skip state mismatch of qwen-prefill-boundary-check (see .omo/notes/gdn-memcheck.md).
#
# Case: the gdn-disc case that failed 6/6 (FP8 KV, 4097-token prompt, 2048 chunk, depth 4,
# graph auto, fresh). Bundle: RT/helper-pattn-auto-gates (a774762e87 + prefill-attn-auto.patch,
# tree-equivalent to 577b99011e) unless RUNTIME_BUNDLE is set.
#
# Arms, interleaved and rotated every repetition (REPS, default 3):
#   attn     memcheck --kernel-name {vio producer, merge}      positive control (6/6 in gdn-disc)
#   unrel    memcheck --kernel-name kns=fp8_embedding_gather    one unrelated kernel instrumented
#   nomatch  memcheck --kernel-name kns=<no such kernel>       tool attached, NOTHING instrumented
#   full     memcheck, no kernel filter (every kernel instrumented; 12/12 clean on 2026-10-30)
#   nopool   attn + MESH_SPECIALIZE_DEVICE_POOL=off            pool reuse across streams
#   notma    attn + NVFP4 SwiGLU/linear-add TMA schedules = cp-async (mbarrier MLP GEMMs out)
#   noprod   attn + MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=off   TMA producer-warp GEMM removed
#   blocking no sanitizer, CUDA_LAUNCH_BLOCKING=1              host-serialized launches only
#   plain    no sanitizer                                      negative control
#   initcheck  once, after the repetitions: initcheck, no filter (uninitialized device reads
#            for the FP8 case; the 26 known errors are host cudaMemcpy reads of token-chain
#            padding in MTP decode, see notepad 06:55, and are not kernel reads)
#   attnlgc  attn with SM clocks locked to LOCK_SM_MHZ (only when LOCK_SM_MHZ is set; needs
#            sudo -n nvidia-smi; clocks are reset on exit)         clock/voltage-margin test
# Every trial also samples SM clock, power and throttle reasons every 250 ms into
# <trial>.clocks.csv, so a failing trial can be correlated with boost transients.
# Reading:
#   unrel/nomatch fail -> attaching the tool (serialization / launch interception / allocation
#                     changes) is enough; the instrumented kernels are not the cause.
#   nomatch passes, attn fails -> instrumentation of the attention kernels matters.
#   nopool passes while attn fails -> device-pool reuse is implicated.
#   noprod passes while attn fails -> fp8_gemm_tail_partial_producer is implicated.
#   notma passes while attn fails  -> the NVFP4 TMA/mbarrier MLP kernels are implicated.
#   full passes while attn fails -> the glitch needs UNinstrumented kernels running at native
#                     speed between sanitizer launches (timing/clock effect, see gdn-memcheck.md).
#   blocking fails -> plain launch serialization exposes it, no sanitizer needed.
#   plain fails    -> not sanitizer-specific at all.
#   attnlgc passes while attn fails -> clock/voltage transients (hardware margin), not code.
# Every trial is classified against REFERENCE (a non-sanitizer-equivalent receipt of the same
# case; default: prefill-attn-san-20261031/model-fp8-synccheck) to tell which side (run/skip)
# deviated, and where (first deviating boundary and region).
#
# Run under a memory cap:
#   systemd-run --user --unit=parity-gdnmc --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/gdn-memcheck-repro-UNIQUE \
#       REPS=3 LOCK_SM_MHZ=2400 bash $RT/inputs/gdn-memcheck-repro.sh > $RT/tmp/gdnmc.out 2>&1"
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-pattn-auto-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SAN=/opt/cuda/bin/compute-sanitizer
TOKENS=$RT/inputs/wiki-32k.txt
REFERENCE=${REFERENCE:-/data/parity4-evidence-20261025/prefill-attn-san-20261031/model-fp8-synccheck/case-0000.json}
REPS=${REPS:-3}
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt" 2>&1 \
    || { echo "GDNMC_FAIL bundle checksum"; exit 1; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$REFERENCE" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
unset CUDA_LAUNCH_BLOCKING
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_KV_DTYPE=fp8 \
    MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
nvidia-smi -i 0 > "$OUT/device-before.txt" 2>&1
CASES=$OUT/cases.json
jq -n '[{prompt_tokens:4097,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:"auto",kv:"fp8",stop_tokens:[],failure:"none"}]' > "$CASES"

# Writes the classifier once; it prints, for run and skip separately, the number of target
# regions (over all boundaries) that differ from REFERENCE and the first such boundary/region.
cat > "$OUT/classify.py" <<'PY'
import json, sys
case, ref = (json.load(open(p)) for p in sys.argv[1:3])
def regs(t): return {r["range"]["name"]: r["data"]["sha256"] for r in t["regions"]}
def side(d, s):
    out = [b["target"] for b in d[s]["boundaries"]] + [d[s]["continuation"]["target"]]
    hid = [b["hidden"].get("sha256") for b in d[s]["boundaries"]]
    return out, hid
words = []
for s in ("run", "skip"):
    got, gh = side(case, s)
    want, wh = side(ref, "run")
    bad, first = 0, None
    for i, (g, w) in enumerate(zip(got, want)):
        rg, rw = regs(g), regs(w)
        diff = [k for k in rw if rg.get(k) != rw[k]]
        bad += len(diff)
        if diff and first is None:
            first = f"b{i}:{diff[0]}"
    hid_bad = sum(1 for a, b in zip(gh, wh) if a != b)
    words.append(f"{s}_dev_regions={bad} {s}_dev_hidden={hid_bad} {s}_first={first}")
print(" ".join(words))
PY

run_trial() { # arm rep
    local arm=$1 rep=$2 name=$1-$2 rc=0
    local -a pre=() envs=()
    case $arm in
        attn) pre=("$SAN" --tool memcheck --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio
                  --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3) ;;
        unrel) pre=("$SAN" --tool memcheck --kernel-name kns=fp8_embedding_gather --error-exitcode 3) ;;
        nomatch) pre=("$SAN" --tool memcheck --kernel-name kns=gdnmc_no_such_kernel --error-exitcode 3) ;;
        nopool) pre=("$SAN" --tool memcheck --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio
                  --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3)
                envs=(MESH_SPECIALIZE_DEVICE_POOL=off) ;;
        full) pre=("$SAN" --tool memcheck --error-exitcode 3) ;;
        notma) pre=("$SAN" --tool memcheck --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio
                  --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3)
               envs=(MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=cp-async
                     MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=cp-async) ;;
        noprod) pre=("$SAN" --tool memcheck --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio
                  --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3)
                envs=(MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=off) ;;
        initcheck) pre=("$SAN" --tool initcheck --error-exitcode 3) ;;
        attnlgc) pre=("$SAN" --tool memcheck --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated_vio
                  --kernel-name kns=attention_prompt_fp8_mma_v3_merge --error-exitcode 3)
                 { sudo -n nvidia-smi -i 0 -lgc "$LOCK_SM_MHZ,$LOCK_SM_MHZ"; } >> "$OUT/clock-lock.log" 2>&1 \
                     || { echo "GDNMC $name SKIPPED clock lock failed" | tee -a "$OUT/summary.txt"; return; } ;;
        blocking) envs=(CUDA_LAUNCH_BLOCKING=1) ;;
        plain) ;;
    esac
    local start=$SECONDS sampler
    nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
        --format=csv,noheader -lms 250 > "$OUT/$name.clocks.csv" 2>&1 &
    sampler=$!
    (for e in "${envs[@]}"; do export "${e?}"; done
     exec timeout --kill-after=30s 7200 "${pre[@]}" "$BUNDLE/xtask" specialize \
        qwen-prefill-boundary-check --artifact "$ART" --tokens "@$TOKENS" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --cases "$CASES" --output "$OUT/$name" \
        > "$OUT/$name.log" 2>&1) || rc=$?
    kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
    [[ $arm == attnlgc ]] && { sudo -n nvidia-smi -i 0 -rgc; } >> "$OUT/clock-lock.log" 2>&1
    local c=$OUT/$name/case-0000.json summary class
    summary=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
    class=$(python3 "$OUT/classify.py" "$c" "$REFERENCE" 2>&1 | tail -1)
    echo "GDNMC $name rc=$rc secs=$((SECONDS - start)) passed=$(jq -r '.all_passed' "$c" 2>/dev/null) \
error=\"$(jq -r '.error // "none"' "$c" 2>/dev/null | cut -c1-90)\" env=${envs[*]:-none} \
${summary:-no-sanitizer} $class" | tee -a "$OUT/summary.txt"
}

arms=(attn unrel nomatch full nopool notma noprod blocking plain)
if [[ -n ${LOCK_SM_MHZ:-} ]]; then
    arms+=(attnlgc)
    trap '{ sudo -n nvidia-smi -i 0 -rgc; } >> "$OUT/clock-lock.log" 2>&1' EXIT
fi
for ((rep = 0; rep < REPS; rep++)); do
    for ((i = 0; i < ${#arms[@]}; i++)); do
        run_trial "${arms[(rep + i) % ${#arms[@]}]}" "$rep"
    done
done
run_trial initcheck 0
grep -E "Uninitialized|by thread|Host Frame|kernel" "$OUT/initcheck-0.log" | sort | uniq -c | sort -rn \
    | head -40 > "$OUT/initcheck-0-sites.txt"
nvidia-smi -i 0 > "$OUT/device-after.txt" 2>&1
for arm in "${arms[@]}" initcheck; do
    total=$(grep -cE "^GDNMC $arm-[0-9]+ " "$OUT/summary.txt")
    failed=$(grep -E "^GDNMC $arm-[0-9]+ " "$OUT/summary.txt" | grep -c "passed=false")
    echo "GDNMC_ARM $arm failed=$failed/$total" | tee -a "$OUT/summary.txt"
done
echo GDNMC_DONE | tee -a "$OUT/summary.txt"
