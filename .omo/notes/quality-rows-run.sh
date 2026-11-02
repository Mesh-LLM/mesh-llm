#!/usr/bin/env bash
# Produce the 8 non-NLL required quality rows of the final parity ROOT on the final bundle.
# Parent-only GPU job: helpers must not execute this script. Run on Carrack as a systemd user unit:
#
#   systemd-run --user --unit=parity-qrows --working-directory=$RT -p MemoryMax=48G -p MemorySwapMax=8G \
#     /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/quality-rows-42800f6278 \
#       bash inputs/quality-rows-run.sh $RT/final-bundle-42800f6278 \
#       /data/parity4-evidence-20261025/final-parity-42800f6278 > tmp/quality-rows.out 2>&1"
#
# Args: BUNDLE (xtask, probes.ptx, SHA256SUMS, SOURCE_REVISION), ROOT (frozen manifest.json, commands.json).
# EVIDENCE_ROOT: new absolute directory. Blocks on /tmp/mesh-specialize-gpu0.lock (no timeout).
# Writes $EVIDENCE_ROOT/quality-rows.json via quality-rows-build.py; merge with quality-rows-merge.sh.
# Scenarios and bindings: .omo/notes/quality-rows.md. Never starts or stops a service.
# PRECHECK_ONLY=1: CPU prechecks and every command line written to $EVIDENCE_ROOT/**/*.command;
# nothing is executed, the GPU lock is not taken.
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=$(cd "${1:-$RT/final-bundle-42800f6278}" && pwd -P) || exit 2
ROOT=$(cd "${2:-/data/parity4-evidence-20261025/final-parity-42800f6278}" && pwd -P) || exit 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BUILD_PY=${QUALITY_ROWS_BUILD:-$HERE/quality-rows-build.py}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENIZER=/data/ai/models/src/Qwen3.8-27B/tokenizer.json
FIX=$RT/inputs/short-eos-fixtures
WIKI=$RT/inputs/wiki-32k.txt
SAN=/opt/cuda/bin/compute-sanitizer
X=$BUNDLE/xtask P=$BUNDLE/probes.ptx M=$ROOT/manifest.json C=$ROOT/commands.json
die() { echo "QUALITY_ROWS_PRECHECK_FAIL: $*" >&2; exit 2; }

# ---- CPU prechecks (before the GPU lock) ----
(cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS) || die "bundle SHA256SUMS"
(cd "$ROOT" && sha256sum -c --quiet INPUTS.sha256) || die "ROOT INPUTS.sha256"
h() { sha256sum "$1" | cut -d' ' -f1; }
jq -e --arg x "$(h "$X")" --arg p "$(h "$P")" --arg r "$(cat "$BUNDLE/SOURCE_REVISION")" --arg t "$(h "$TOKENIZER")" '
    .builds.ours.executable_sha256==$x and .builds.ours.ptx_sha256==$p and
    .builds.ours.source_revision==$r and .builds.ours.tokenizer_sha256==$t and
    ([.required_quality[]|select(.kind!="nll")]|length)==8' "$M" >/dev/null || die "manifest ours identity/tokenizer/keys"
ADAPTER=$(jq -r '[.jobs[]|select(.side=="ninfer")|.args[(.args|index("--adapter"))+1]]|unique|.[0]' "$C")
LIBS=$(jq -r '[.jobs[]|select(.side=="ninfer")|.args[(.args|index("--library-path"))+1]]|unique|.[0]' "$C")
(cd "$(dirname "$ADAPTER")" && sha256sum -c --quiet SHA256SUMS) || die "adapter SHA256SUMS"
[[ $(h "$(dirname "$ADAPTER")/SHA256SUMS") == $(jq -r .builds.ninfer.build_receipt_sha256 "$M") ]] || die "adapter receipt"
jq -e '.stop_tokens==[248044,248046] and ([.prompts[].name]|sort)==["digit","ok","planet","yes"]' \
    "$FIX/manifest.json" >/dev/null || die "short-eos fixtures manifest"
for name in ok digit planet yes; do
    [[ $(h "$FIX/$name.txt") == $(jq -r --arg n "$name" '.prompts[]|select(.name==$n)|.file_sha256' "$FIX/manifest.json") ]] \
        || die "fixture $name sha"
done
for f in "$X" "$P" "$ART" "$WIKI" "$SAN" "$BUILD_PY" "$ADAPTER"; do [[ -e $f ]] || die "missing $f"; done
python3 -m py_compile "$BUILD_PY" || die "builder does not compile"
mkdir "$OUT" || die "EVIDENCE_ROOT exists"
mkdir -p "$OUT"/{gen,task,operator,state,san,tmp/cuda,tmp/cache}
cp "$0" "$BUILD_PY" "$OUT/"
sha256sum "$X" "$P" "$ART" "$WIKI" "$TOKENIZER" "$FIX"/*.txt "$FIX/manifest.json" "$M" "$C" \
    "$ADAPTER" "$0" "$BUILD_PY" > "$OUT/inputs.sha256"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/tmp/cuda" XDG_CACHE_HOME="$OUT/tmp/cache"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0

run() { # STEM COMMAND...: log STEM.log, exit STEM.rc; never aborts the batch
    local stem=$1; shift
    printf '%q ' "$@" > "$stem.command"; printf '\n' >> "$stem.command"
    if [[ ${PRECHECK_ONLY:-0} == 1 ]]; then printf 'PLAN %s\n' "${stem#"$OUT"/}"; return 0; fi
    local rc=0
    timeout --kill-after=30s "${ROW_TIMEOUT:-7200}" "$@" > "$stem.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$stem.rc"
    printf 'QROW %s rc=%s %s\n' "${stem#"$OUT"/}" "$rc" "$(date -Is)"
}
job_env() { # PROFILE N: the frozen ours job environment, cache paths moved under OUT
    jq -r --arg p "$1" --argjson n "$2" '.jobs[]|select(.side=="ours" and .pair==0 and
        .cell.profile==$p and .cell.input_tokens==$n)|.env[]|"\(.[0])=\(.[1])"' "$C" |
        sed -E "s#^(TMPDIR|CUDA_CACHE_PATH|XDG_CACHE_HOME)=.*#\1=__#" |
        sed -e "s#^TMPDIR=__#TMPDIR=$OUT/tmp#" -e "s#^CUDA_CACHE_PATH=__#CUDA_CACHE_PATH=$OUT/tmp/cuda#" \
            -e "s#^XDG_CACHE_HOME=__#XDG_CACHE_HOME=$OUT/tmp/cache#"
}

# ---- GPU0 (blocking; waits behind queued units) ----
if [[ ${PRECHECK_ONLY:-0} != 1 ]]; then
    exec 9>/tmp/mesh-specialize-gpu0.lock
    flock 9
    echo "QUALITY_ROWS_GPU_START $(date -Is)"
    [[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]] || die "comfyui-mcp must remain off"
    free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] && (( free >= 30000 )) || die "GPU requires >=30000 MiB free"
    nvidia-smi -i 0 > "$OUT/device-before.txt"
fi

# 1. generation (kv bf16/fp8, mode mtp4): the frozen matrix cells, MTP4 candidate vs plain control.
for kv in bf16 fp8; do for n in 512 106; do for profile in "$kv-off" "$kv-mtp4"; do
    mapfile -t envv < <(job_env "$profile" "$n")
    mapfile -t args < <(jq -r --arg p "$profile" --argjson n "$n" '.jobs[]|select(.side=="ours" and
        .pair==0 and .cell.profile==$p and .cell.input_tokens==$n)|.args[]' "$C")
    exe=$(jq -r --arg p "$profile" --argjson n "$n" '.jobs[]|select(.side=="ours" and .pair==0 and
        .cell.profile==$p and .cell.input_tokens==$n)|.executable' "$C")
    [[ $exe == "$X" && ${#envv[@]} -gt 5 && ${args[-2]} == --output ]] || die "job $profile/$n"
    args[-1]=$OUT/gen/$profile-$n
    run "$OUT/gen/$profile-$n" env -i "${envv[@]}" "$exe" "${args[@]}"
done; done; done

# 2. task (bf16): exact-match answers on the four pinned short chat fixtures.
python3 - "$FIX/manifest.json" "$FIX" "$OUT/task" <<'PY'
import json, struct, sys
manifest, fix, out = sys.argv[1:4]
names = ["ok", "digit", "planet", "yes"]
prompts = {p["name"]: p["tokens"] for p in json.load(open(manifest))["prompts"]}
for n in names:
    assert [int(t) for t in open(f"{fix}/{n}.txt").read().strip().split(",")] == prompts[n], n
json.dump({"prompts": {n: prompts[n] for n in names}}, open(f"{out}/fixtures.json", "x"))
json.dump({"prompts": [prompts[n] for n in names]}, open(f"{out}/sequence.json", "x"))
open(f"{out}/first.u32", "xb").write(b"".join(struct.pack("<I", t) for t in prompts[names[0]]))
PY
for arm in control candidate; do
    profile=bf16-off; [[ $arm == candidate ]] && profile=bf16-mtp4
    mapfile -t envv < <(job_env "$profile" 106)
    for name in ok digit planet yes; do
        run "$OUT/task/ours-$arm-$name" env -i "${envv[@]}" "$X" specialize qwen-model-bench \
            --artifact "$ART" --tokens "@$FIX/$name.txt" --output-tokens 16 --repetitions 1 \
            --ptx "$P" --device 0 --output "$OUT/task/ours-$arm-$name.json" --capacity 40960
    done
done
mkdir -p "$OUT/task/ninfer"
run "$OUT/task/ninfer" env -i LD_LIBRARY_PATH="$LIBS" CUDA_VISIBLE_DEVICES=0 "$ADAPTER" \
    --artifact "$ART" --tokens "$OUT/task/first.u32" --sequence "$OUT/task/sequence.json" --device 0 \
    --max-context 40960 --prefill-chunk 2048 --kv bf16 --speculation 0 --proposal-head full \
    --output-tokens 16 --temperature 0 --seed 1 --allow-prefix-reuse false --stop none \
    --warmup-output-tokens 2 --warmup 1 --repetitions 1 --output "$OUT/task/ninfer/adapter-report.json"

# 3. operator (bf16): the independent operator-check suite on the final bundle.
# run-qualification.sh operators() plus the checks that qualified the promoted defaults.
printf '%s\n' prefill-small-kernels-check kv-fp8-prompt-mma-v3-check attn-prep-fused-check \
    fp8-gemm-tail-check gdn-prefill-fused-check nvfp4-verify-down-v2-check gdn-verify-v2-check \
    mtp-draft-fp8-kv-check prefill-residual-norm-check kv-fp8-verify-v2-check kv-fp8-grouped-check \
    kv-fp8-prompt-mma-check kv-fp8-verify-mma-check verify-down-add-check verify-fp8-swiglu-check \
    fp8-verify-path-check canonical-fp8-rows-check canonical-fp8-add-rows-check \
    canonical-nvfp4-rows-check canonical-gdn-conv-check canonical-fp8-attention-check \
    canonical-bf16-attention-check verify-attention-mma-check fp8-prefill-mainloop-check \
    prefill-fused-quant-check native-mtp-q8-fc-mma-check mtp-ops-check fp8-swiglu-tma-check \
    > "$OUT/operator/checks.txt"
while read -r check; do
    run "$OUT/operator/$check" "$X" specialize "$check" --ptx "$P" --device 0 --output "$OUT/operator/$check.json"
done < "$OUT/operator/checks.txt"

# Boundary harness environment: run-qualification.sh main(), default (non-canonical) target, BF16, graphs auto.
bnd=(env -i PATH=/usr/bin:/bin:/opt/cuda/bin "HOME=$HOME" "TMPDIR=$OUT/tmp" "CUDA_CACHE_PATH=$OUT/tmp/cuda"
     "XDG_CACHE_HOME=$OUT/tmp/cache" CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
     MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_CANONICAL_TARGET=off
     MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto)

# 4. state (bf16): target/draft defined state at the 2047/2048/2049 chunk boundary, run vs skip head.
jq -n '[["fresh","retained_fused"][] as $path | [2047,2048,2049][] as $n |
    {prompt_tokens:$n,chunk_rows:2048,capacity:40960,output_tokens:16,path:$path,depth:4,
     graph:"auto",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$OUT/state/cases.json"
run "$OUT/state/run" "${bnd[@]}" "$X" specialize qwen-prefill-boundary-check --artifact "$ART" \
    --tokens "@$WIKI" --ptx "$P" --device 0 --cases "$OUT/state/cases.json" --output "$OUT/state/out"

# 5. memcheck / synccheck / racecheck (bf16): the 2049-token boundary case (vattnfix-run.sh, pdlv-run.sh).
# Whole-model racecheck is OOM-killed at 48G (notepad 04:45, 06:42): racecheck is filtered to the
# verify/draft entries (pdlv-run.sh:37-39, mtpops2-run.sh:50), excluding the prefill GEMMs (fp8_a8_).
RACECHECK_KNS=${RACECHECK_KNS:-attention_split_fine_bf16_mma native_mtp_ mtp_ gdn_verify gdn_recurrent_ninfer_record
    gdn_gating_small_t gdn_qk_norm_rows gdn_gated_rms_norm_ninfer_rows residual_norm_bf16_v2
    embedding_norm_bf16_v2 residual_add_bf16 fp8_embedding_gather fp8_a16_small_t_ fp8_a16_simt_
    nvfp4_verify_down_add_v2 nvfp4_swiglu_small_t_w8s2 fp8_verify_swiglu_w4s1 attention_qk_prepare
    attention_kv_append attention_gate_bf16 fp8_a16_head_mma_rows greedy_bf16_}
filt=()
for k in $RACECHECK_KNS; do filt+=(--kernel-name "kns=$k"); done
printf '%s\n' "${filt[@]}" > "$OUT/san/racecheck.filter"
# racecheck: the union of one capped run per kernel family (inputs/racecheck-full.sh, which covers every
# default-stack kernel), because one unfiltered or 22-filter racecheck of this case exceeds 48G.
for tool in memcheck synccheck; do
    jq -n '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",depth:4,
        graph:"auto",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$OUT/san/$tool-cases.json"
    extra=(); [[ $tool == racecheck ]] && extra=("${filt[@]}")
    run "$OUT/san/$tool" "${bnd[@]}" "$SAN" --tool "$tool" "${extra[@]}" --error-exitcode 3 \
        "$X" specialize qwen-prefill-boundary-check --artifact "$ART" --tokens "@$WIKI" --ptx "$P" \
        --device 0 --cases "$OUT/san/$tool-cases.json" --output "$OUT/san/$tool"
done
RCF=${RACECHECK_FULL_DIR:-$OUT/san/racecheck-families}
if [[ ${PRECHECK_ONLY:-0} != 1 ]]; then
    exec 9>&-  # racecheck-full.sh takes the GPU lock itself
    BUNDLE="$BUNDLE" bash "$RT/inputs/racecheck-full.sh" bf16 auto "$RCF" > "$OUT/san/racecheck.log" 2>&1
    echo "$?" > "$OUT/san/racecheck.rc"; echo "QROW san/racecheck rc=$(cat "$OUT/san/racecheck.rc") $(date -Is)"
    exec 9>/tmp/mesh-specialize-gpu0.lock; flock 9
fi
if [[ ${PRECHECK_ONLY:-0} == 1 ]]; then echo "QUALITY_ROWS_PRECHECK_PASS plan=$OUT"; exit 0; fi
nvidia-smi -i 0 > "$OUT/device-after.txt"
echo "QUALITY_ROWS_GPU_END $(date -Is)"
exec 9>&-

# ---- CPU: build rows from the artifacts ----
rc=0
python3 "$BUILD_PY" "$OUT" "$M" "$BUNDLE" "$TOKENIZER" | tee "$OUT/build.out" || rc=$?
(( rc == 0 )) || { echo "QUALITY_ROWS_BUILD_FAIL rc=$rc"; exit 1; }
du -sh "$OUT" | tee -a "$OUT/build.out"
echo "QUALITY_ROWS_DONE rows=$OUT/quality-rows.json (merge: quality-rows-merge.sh ROOT $OUT)"
