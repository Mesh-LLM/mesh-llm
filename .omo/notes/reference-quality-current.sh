#!/usr/bin/env bash
# Parent GPU queue only: bash reference-quality-current.sh RT NEW_OUT
# Requires RUNNER_E, a reviewed runner overlay. No rebuild; frozen binary identity
# and link provenance require external review. Text is tokenized by NInfer; this
# capture does not prove tokenizer identity or token-ID equivalence.
set -euo pipefail
[[ $# == 2 ]] || { printf 'usage: RUNNER_E=... bash %s RT NEW_OUT\n' "$0" >&2; exit 2; }
RT=$(realpath -e "$1")
DEST=$2
E=${RUNNER_E:?reviewed qualification runner overlay required}
[[ $DEST == /* && $E == /* ]] || exit 2
E=$(realpath -e "$E")
PARENT=$(realpath -e "$(dirname "$DEST")")
EVIDENCE=$(realpath -e "$RT/evidence")
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || exit 2
[[ $(basename "$DEST") != . && $(basename "$DEST") != .. ]] || exit 2
OUT="$PARENT/$(basename "$DEST")"
[[ ! -e $OUT && ! -L $OUT ]] || { printf 'output exists: %s\n' "$OUT" >&2; exit 2; }
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
BUILD="$NI/build/rtx5090-dev"
PPL="$BUILD/apps/ninfer-perplexity"
LIB="$BUILD/src/runtime/libninfer_engine.a"
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
CORPUS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice/manifest.json
PIN=2c94555b8a74c3feff25df8a50b767c22961e559
LD_PATH="$BUILD/lib:/opt/cuda/targets/x86_64-linux/lib"
SCRIPT=$(realpath -e "$0")
test -x "$PPL"
for p in "$LIB" "$MODEL" "$CORPUS" "$BUILD/build.ninja" "$BUILD/CMakeCache.txt" "$BUILD/compile_commands.json" "$E/run-qualification.sh"; do test -s "$p"; done
# shellcheck source=/dev/null
source "$E/run-qualification.sh"
for f in snapshot_environment clear_specialize_environment; do declare -F "$f" >/dev/null; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x -w 86400 9
[[ ! -e $OUT && ! -L $OUT ]] || exit 2
umask 077
mkdir "$OUT"
observed=0
inputs_ready=0
finish() {
    local rc=$? post=0
    trap - EXIT
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || post=1
        cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || post=1
        cmp -s "$OUT/comfy-before.txt" "$OUT/comfy-after.txt" || post=1
    fi
    if [[ $inputs_ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
    fi
    if (( post != 0 )); then rc=2; fi
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    local inventory_failed=0
    python3 - "$OUT" <<'PYHASH' || inventory_failed=1
import hashlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
excluded = {'home', 'tmp', 'cuda-cache', 'cache'}
with (root / 'evidence.sha256').open('x') as result:
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or rel.parts[0] in excluded or rel.name == 'evidence.sha256':
            continue
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        result.write(f'{digest.hexdigest()}  {rel}\n')
PYHASH
    if (( inventory_failed != 0 )); then
        printf '2\n' > "$OUT/runner.exit-code"
        rc=2
    fi
    exit "$rc"
}
trap finish EXIT
observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
clear_specialize_environment
for key in ${!MESH_@}; do unset "$key"; done
mkdir "$OUT/home" "$OUT/tmp" "$OUT/cuda-cache" "$OUT/cache" "$OUT/corpus"
# The exact full-mode text inputs are copied before scoring, preserving relative paths.
python3 - "$CORPUS" "$OUT/corpus" > "$OUT/corpus-files.tsv" <<'PY'
import json
import pathlib
import shutil
import sys

manifest = pathlib.Path(sys.argv[1]).resolve(strict=True)
out = pathlib.Path(sys.argv[2])
root = json.loads(manifest.read_text())
streams = root['streams']
by_id = {s['id']: s for s in streams}
ids = root['modes']['full']
expected = {'wikitext-00', 'pg19-00', 'ninfer-00', 'zhwiki-00'}
if len(by_id) != len(streams) or len(ids) != 4 or set(ids) != expected:
    raise SystemExit('unexpected or duplicate corpus streams')
if root['corpus_id'] != 'ninfer-ppl-1m-v1-slice12k':
    raise SystemExit('unexpected corpus ID')
shutil.copyfile(manifest, out / 'manifest.json')
for stream_id in ids:
    rel = pathlib.PurePosixPath(by_id[stream_id]['path'])
    if rel.is_absolute() or not rel.parts or '..' in rel.parts:
        raise SystemExit(f'invalid corpus path: {rel}')
    src = manifest.parent.joinpath(*rel.parts).resolve(strict=True)
    if not src.is_relative_to(manifest.parent) or not src.is_file():
        raise SystemExit(f'corpus stream escapes manifest directory: {src}')
    dst = out.joinpath(*rel.parts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if src.read_bytes() != dst.read_bytes():
        raise SystemExit(f'corpus copy mismatch: {src}')
    if dst.stat().st_size == 0:
        raise SystemExit(f'empty stream: {src}')
    print(f'{stream_id}\t{src}\t{dst}')
PY
# Pin check and archive describe the current source checkout, not the binary build.
GIT_MASTER=1 git -C "$NI" rev-parse HEAD > "$OUT/source-revision.txt"
[[ $(<"$OUT/source-revision.txt") == "$PIN" ]]
GIT_MASTER=1 git -C "$NI" status --porcelain=v1 --untracked-files=all > "$OUT/source-status.txt"
GIT_MASTER=1 git -C "$NI" diff --quiet HEAD --
GIT_MASTER=1 git -C "$NI" archive --format=tar "$PIN" > "$OUT/source.tar"
ninja -C "$BUILD" -t query apps/ninfer-perplexity > "$OUT/ninja-query.txt"
ninja -C "$BUILD" -t commands apps/ninfer-perplexity > "$OUT/ninja-commands.txt"
cp "$BUILD/build.ninja" "$BUILD/CMakeCache.txt" "$BUILD/compile_commands.json" "$OUT/"
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$LD_PATH" ldd "$PPL" > "$OUT/ldd.txt" 2>&1
if grep -Fq 'not found' "$OUT/ldd.txt"; then printf 'unresolved shared library\n' >&2; exit 1; fi
nvidia-smi -i 0 -q -x > "$OUT/gpu-before.xml"
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ ! $free =~ ^[0-9]+$ ]] || (( free < 30000 )); then
    printf 'insufficient free GPU memory: %s MiB\n' "$free" >&2
    exit 1
fi
printf '%s\n' "$free" > "$OUT/gpu-free-mib.txt"
python3 - "$OUT/gpu-before.xml" > "$OUT/cuda-driver-api.json" <<'PYCUDA'
import ctypes
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

xml = ET.parse(pathlib.Path(sys.argv[1])).getroot()
gpu = xml.find('gpu')
expected = 'GPU-80ded6bd-1a89-2628-3d94-902187dbab1d'
if gpu is None or gpu.findtext('uuid') != expected:
    raise SystemExit('unexpected nvidia-smi GPU0 UUID')
lib = ctypes.CDLL('libcuda.so.1')
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuInit.restype = ctypes.c_int
lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.cuDeviceGet.restype = ctypes.c_int
lib.cuDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.cuDeviceGetUuid.restype = ctypes.c_int
lib.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.cuDriverGetVersion.restype = ctypes.c_int
init = lib.cuInit(0)
version = ctypes.c_int()
status = lib.cuDriverGetVersion(ctypes.byref(version)) if init == 0 else None
device = ctypes.c_int()
dev_status = lib.cuDeviceGet(ctypes.byref(device), 0) if init == 0 else None
uuid = (ctypes.c_ubyte * 16)()
uuid_status = lib.cuDeviceGetUuid(ctypes.byref(uuid), device.value) if dev_status == 0 else None
actual_uuid = bytes(uuid).hex() if uuid_status == 0 else None
print(json.dumps({'cuInit_result': init, 'cuDriverGetVersion_result': status,
                  'cuda_driver_api_version': version.value if status == 0 else None,
                  'cuDeviceGet_result': dev_status, 'cuDeviceGetUuid_result': uuid_status,
                  'device_ordinal': 0, 'device_uuid_hex': actual_uuid}))
if init != 0 or status != 0 or dev_status != 0 or uuid_status != 0:
    raise SystemExit('CUDA driver API query failed')
if actual_uuid != expected.removeprefix('GPU-').replace('-', ''):
    raise SystemExit('CUDA ordinal 0 does not match expected GPU UUID')
PYCUDA
# Absolute paths are retained for rechecking, including exact scored text bytes.
sha256sum "$SCRIPT" "$E/run-qualification.sh" "$PPL" "$LIB" "$MODEL" "$CORPUS" \
    "$BUILD/build.ninja" "$BUILD/CMakeCache.txt" "$BUILD/compile_commands.json" \
    "$OUT/source.tar" "$OUT/corpus/manifest.json" > "$OUT/inputs.sha256"
while IFS= read -r -d '' file; do sha256sum "$file" >> "$OUT/inputs.sha256"; done \
    < <(find "$OUT/corpus" -type f ! -name manifest.json -print0 | sort -z)
while IFS=$'\t' read -r _stream_id original _copied; do
    sha256sum "$original" >> "$OUT/inputs.sha256"
done < "$OUT/corpus-files.tsv"
inputs_ready=1
printf '%s  %s\n' \
    18324c39dbc5e7302838c8a2e4fd1c70f0e927c07798f3233c3cba1b75709451 "$PPL" \
    74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82 "$MODEL" \
    6cb683e5fd7c2712586a1c1d7d7134ff7341ce627b20c61b1832a8fbc480d260 "$CORPUS" \
    > "$OUT/expected-inputs.sha256"
sha256sum -c "$OUT/expected-inputs.sha256" > "$OUT/expected-inputs-check.log"
printf '%s\n' 'INCOMPLETE: external review required for original binary build/link, actual tokenizer resource and token IDs.' > "$OUT/provenance-gaps.txt"
ENV_VARS=("HOME=$OUT/home" 'PATH=/usr/bin:/bin' "LD_LIBRARY_PATH=$LD_PATH"
    'CUDA_VISIBLE_DEVICES=0' "TMPDIR=$OUT/tmp"
    "CUDA_CACHE_PATH=$OUT/cuda-cache" "XDG_CACHE_HOME=$OUT/cache")
printf '%s\n' "${ENV_VARS[@]}" > "$OUT/environment.txt"
for kv in bf16 fp8; do
    for context in 512 4096 8192; do
        stride=$((context / 2))
        name="ppl-$kv-c$context-s$stride"
        args=("$PPL" "$MODEL" --corpus "$OUT/corpus/manifest.json" --context "$context"
            --stride "$stride" --kv-dtype "$kv" --device 0 --output "$OUT/$name")
        python3 - "$OUT/$name.argv.json" "${args[@]}" <<'PY'
import json
import sys
with open(sys.argv[1], 'x') as out:
    json.dump(sys.argv[2:], out, indent=2)
    out.write('\n')
PY
        printf '%q ' "${args[@]}" > "$OUT/$name.command"
        printf '\n' >> "$OUT/$name.command"
        rc=0
        env -i "${ENV_VARS[@]}" timeout --kill-after=15s 1800 "${args[@]}" > "$OUT/$name.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$OUT/$name.exit-code"
        printf '%s\n' 'timeout process status; 124/137 indicate timeout/kill, not scorer exit' > "$OUT/$name.exit-kind"
        if (( rc != 0 )); then printf 'scoring failed: %s exit=%s\n' "$name" "$rc" >&2; exit "$rc"; fi
        jq -e --arg kv "$kv" --argjson c "$context" --argjson s "$stride" \
            '.overall.scored_tokens == 49148 and (.streams | length) == 4 and
             .execution.context_tokens == $c and .execution.stride_tokens == $s and
             (.execution.kv_dtype == $kv or ($kv == "fp8" and .execution.kv_dtype == "fp8-e4m3-r256"))' \
            "$OUT/$name/report.json" > "$OUT/$name.validation.json"
    done
done
nvidia-smi -i 0 -q -x > "$OUT/gpu-after.xml"
printf 'REFERENCE_CAPTURE_DONE output=%s; provenance review remains required\n' "$OUT"
