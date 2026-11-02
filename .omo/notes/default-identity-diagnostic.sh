#!/usr/bin/env bash
# One native default-path diagnostic, not a waiver or full qualification.
set -euo pipefail
RT=${1:?Carrack workspace root}
OUT=${2:?new absolute evidence directory}
E=${RUNNER_E:?separate reviewed runner overlay}
VARIANT=${IDENTITY_VARIANT:-default}
case "$VARIANT" in default|separate-gdn|verify-gdn-off|fiverow-off|verify-baseline|canonical-control) ;; *) exit 2 ;; esac
[[ $OUT == /* && $E == /* ]]
source "$E/run-qualification.sh"
here=$E
ROOT=$RT
BUNDLE="$RT/attention-bundle-d712954489"
X="$BUNDLE/xtask"
P="$BUNDLE/probes.ptx"
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
mkdir "$OUT"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums.log"
jq -n '[{prompt_tokens:2047,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$OUT/case.json"
sha256sum "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" "$OUT/case.json" "$0" \
    > "$OUT/inputs.sha256"
clear_specialize_environment
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on
case "$VARIANT" in
    default) ;;
    separate-gdn) export MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=separate ;;
    verify-gdn-off) export MESH_SPECIALIZE_VERIFY_FUSED_GDN=off ;;
    fiverow-off) export MESH_SPECIALIZE_FIVEROW_PROJ=off ;;
    verify-baseline) export MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline ;;
    canonical-control) export MESH_SPECIALIZE_CANONICAL_TARGET=on ;;
esac
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=)' > "$OUT/environment.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
snapshot_environment before
postcheck=0
trap '
    rc=$?; postcheck=0
    trap - EXIT
    snapshot_environment after || postcheck=1
    cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || postcheck=1
    cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || postcheck=1
    [[ $postcheck == 0 ]] || rc=2
    exit "$rc"
' EXIT
printf 'DEFAULT_IDENTITY_DIAGNOSTIC_START\n'
run_command default-identity "$X" specialize qwen-prefill-boundary-check \
    --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$P" --device 0 \
    --cases "$OUT/case.json" --output "$OUT/native"
printf '%s\n' "$COMMAND_RC" > "$OUT/exit-code.txt"
printf 'DEFAULT_IDENTITY_DIAGNOSTIC_DONE exit=%s report=%s\n' "$COMMAND_RC" "$OUT/native/case-0000.json"
exit "$COMMAND_RC"
