#!/usr/bin/env bash
# Parent GPU queue only; caller holds /tmp/mesh-specialize-gpu0.lock throughout.
# No scorer completion is claimed. GDB intentionally kills only its own inferior.
set -euo pipefail
[[ $# == 2 ]] || { printf 'usage: RUNNER_E=... TOKEN_OBSERVE_CANDIDATE=... TOKEN_OBSERVE_ABI=... TOKEN_OBSERVE_SOURCE_LIST=... bash %s RT NEW_OUT\n' "$0" >&2; exit 2; }
RT=$(realpath -e "$1")
E=$(realpath -e "${RUNNER_E:?reviewed runner overlay}")
CANDIDATE=$(realpath -e "${TOKEN_OBSERVE_CANDIDATE:?candidate streams JSON}")
ABI=$(realpath -e "${TOKEN_OBSERVE_ABI:?parent-reviewed disassembly receipt}")
SOURCE_LIST=$(realpath -e "${TOKEN_OBSERVE_SOURCE_LIST:?newline-delimited absolute source paths}")
[[ ${TOKEN_OBSERVE_ABI_REVIEWED:-} == rdi-sret_rdx-len_rcx-ptr_x86_64 ]] || exit 2
[[ ${TOKEN_OBSERVE_PARENT_GPU_LOCK_HELD:-} == 1 ]] || exit 2
[[ $2 == /* && ! -e $2 && ! -L $2 ]] || exit 2
PARENT=$(realpath -e "$(dirname "$2")")
EVIDENCE=$(realpath -e "$RT/evidence")
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || exit 2
[[ $(basename "$2") != . && $(basename "$2") != .. ]] || exit 2
OUT="$PARENT/$(basename "$2")"
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
BUILD="$NI/build/rtx5090-dev"
PPL="$BUILD/apps/ninfer-perplexity"
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
CORPUS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice/manifest.json
SCRIPT=$(realpath -e "$0")
OBSERVER=$(realpath -e "$(dirname "$SCRIPT")/reference-token-observe.py")
SYMBOL=_ZNK6ninfer6Engine13tokenize_textESt17basic_string_viewIcSt11char_traitsIcEE
for p in "$PPL" "$MODEL" "$CORPUS" "$CANDIDATE" "$ABI" "$SOURCE_LIST" "$OBSERVER" "$E/run-qualification.sh"; do test -s "$p"; done
test -x /usr/bin/gdb
# The reviewed overlay must be source-safe, with its main guard intact.
source "$E/run-qualification.sh"
for helper in snapshot_environment clear_specialize_environment; do declare -F "$helper" >/dev/null; done
umask 077
mkdir "$OUT"
observed=0
ready=0
finish() {
    local rc=$? post=0
    trap - EXIT
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        for name in services containers comfy; do
            cmp -s "$OUT/$name-before.txt" "$OUT/$name-after.txt" || post=1
        done
    fi
    if [[ $ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
    fi
    [[ $post == 0 ]] || rc=2
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    exit "$rc"
}
trap finish EXIT
observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
clear_specialize_environment
for key in ${!MESH_@}; do unset "$key"; done
mkdir "$OUT/home" "$OUT/tmp" "$OUT/cuda-cache" "$OUT/cache" "$OUT/corpus"
# Copy exact source bytes; read_bytes in corpus.cpp uses binary input, no truncation.
python3 - "$CORPUS" "$OUT/corpus" <<'PY'
import json
from pathlib import Path
import shutil
import sys
src, dst = map(Path, sys.argv[1:])
root = json.loads(src.read_bytes())
shutil.copyfile(src, dst / 'manifest.json')
for stream in root['streams']:
    rel = Path(stream['path'])
    if rel.is_absolute() or '..' in rel.parts:
        raise SystemExit('unsafe stream path')
    original = (src.parent / rel).resolve(strict=True)
    if not original.is_relative_to(src.parent.resolve()):
        raise SystemExit('stream escapes corpus')
    target = dst / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, target)
    if original.read_bytes() != target.read_bytes():
        raise SystemExit('copy differs')
PY
cp "$ABI" "$OUT/abi-reviewed.txt"
cp "$CANDIDATE" "$OUT/candidate-streams.json"
sha256sum "$SCRIPT" "$OBSERVER" "$E/run-qualification.sh" "$PPL" "$MODEL" "$CORPUS" \
    "$CANDIDATE" "$ABI" "$SOURCE_LIST" /usr/bin/gdb > "$OUT/inputs.sha256"
source_count=0
while IFS= read -r path || [[ -n $path ]]; do
    [[ $path == /* && -s $path ]] || exit 2
    sha256sum "$path" >> "$OUT/inputs.sha256"
    source_count=$((source_count + 1))
done < "$SOURCE_LIST"
(( source_count >= 3 )) || { printf 'list must include actual main, corpus, and engine source\n' >&2; exit 2; }
while IFS= read -r -d '' path; do sha256sum "$path" >> "$OUT/inputs.sha256"; done \
    < <(find "$OUT/corpus" -type f -print0)
sha256sum "$OUT/candidate-streams.json" "$OUT/abi-reviewed.txt" >> "$OUT/inputs.sha256"
ready=1
# Bind to the already-reviewed frozen scorer/model/manifest, without rebuilding.
printf '%s  %s\n' \
    18324c39dbc5e7302838c8a2e4fd1c70f0e927c07798f3233c3cba1b75709451 "$PPL" \
    74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82 "$MODEL" \
    6cb683e5fd7c2712586a1c1d7d7134ff7341ce627b20c61b1832a8fbc480d260 "$CORPUS" \
    > "$OUT/expected-inputs.sha256"
sha256sum -c "$OUT/expected-inputs.sha256" > "$OUT/expected-inputs-check.log"
# nm confirms symbol by name; no fixed address or PIE offset is used.
nm --defined-only "$PPL" > "$OUT/symbols.txt"
python3 - "$OUT/symbols.txt" "$SYMBOL" <<'PY'
from pathlib import Path
import sys
matches = [line for line in Path(sys.argv[1]).read_text().splitlines() if line.split()[-1:] == [sys.argv[2]]]
if len(matches) != 1:
    raise SystemExit('expected exactly one defined tokenize_text symbol')
PY
ENV_VARS=("HOME=$OUT/home" 'PATH=/usr/bin:/bin' 'LC_ALL=C' 'PYTHONDONTWRITEBYTECODE=1'
    "LD_LIBRARY_PATH=$BUILD/lib:/opt/cuda/targets/x86_64-linux/lib" 'CUDA_VISIBLE_DEVICES=0'
    "TMPDIR=$OUT/tmp" "CUDA_CACHE_PATH=$OUT/cuda-cache" "XDG_CACHE_HOME=$OUT/cache"
    "TOKEN_OBSERVE_OUT=$OUT" "TOKEN_OBSERVE_MANIFEST=$OUT/corpus/manifest.json"
    "TOKEN_OBSERVE_CANDIDATE=$OUT/candidate-streams.json")
printf '%s\n' "${ENV_VARS[@]}" > "$OUT/environment.txt"
printf '%s\n' 'parent reviewed rdi=sret rdx=len rcx=ptr; parent owns GPU lock; scorer completion NOT requested' > "$OUT/scope.txt"
args=(/usr/bin/gdb --nx --nh --batch -iex 'set auto-load off' -iex 'set debuginfod enabled off'
    -ex "source $OBSERVER" --args "$PPL" "$MODEL" --corpus "$OUT/corpus/manifest.json"
    --context 512 --stride 256 --kv-dtype bf16 --device 0 --output "$OUT/unused-scoring-output")
printf '%q ' env -i "${ENV_VARS[@]}" timeout --kill-after=15s 600 "${args[@]}" > "$OUT/command.txt"
printf '\n' >> "$OUT/command.txt"
rc=0
env -i "${ENV_VARS[@]}" timeout --kill-after=15s 600 "${args[@]}" > "$OUT/gdb.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$OUT/gdb-timeout.exit-code"
printf '%s\n' 'timeout/GDB observer status, not scorer exit; 124/137 are timeout/kill' > "$OUT/gdb-timeout.exit-scope"
(( rc == 0 )) || exit "$rc"
python3 - "$OUT/observation.json" <<'PY'
import json
from pathlib import Path
import sys
r = json.loads(Path(sys.argv[1]).read_bytes())
if not (r['observer_complete'] and r['tokens_match_candidate'] and r['inferior_terminated']
        and not r['scoring_completed'] and r['entered_calls'] == r['completed_calls'] == 4):
    raise SystemExit('observer receipt incomplete or tokens differ')
PY
printf 'TOKEN_OBSERVATION_COMPLETE; scorer intentionally terminated before scoring\n'
