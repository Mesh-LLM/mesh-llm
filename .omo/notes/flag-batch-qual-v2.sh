#!/usr/bin/env bash
# Parent/operator only (Carrack GPU0). Grouped flag-batch qualification: many opt-in candidates, one bundle, one run.
#   ARMS_FILE: one arm per line, "name ENV=VAL [ENV=VAL ...]". A line "base" (no env) is required and is the identity
#              reference. Combination arms are just lines with several flags.
#   CHECKS_FILE: optional, one xtask operator-check subcommand per line (run plain, then memcheck/synccheck/racecheck).
#   CHECK_REPEATS: plain runs per operator check (default 1; v2, 2026-11-07, after the S2 nondeterminism).
#   CELLS: "kv:length" list (default "bf16:106 bf16:192 bf16:512 fp8:106 fp8:192 fp8:512"); PAIRS (default 7).
# Per pair, every arm runs once in a fresh process, in an order rotated by the pair index (each arm takes each
# position about equally). Token identity per arm vs base per pair; samples.tsv gets one row per arm run.
# Usage: BUNDLE=<product dir> ARMS_FILE=... [CHECKS_FILE=...] EVIDENCE_ROOT=$RT/evidence/<new>-vN bash flag-batch-qual.sh
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
B=${BUNDLE:?bundle dir}; X=$B/xtask; P=$B/probes.ptx
OUT=${EVIDENCE_ROOT:?fresh evidence dir}; ARMS_FILE=${ARMS_FILE:?arms file}
CELLS=${CELLS:-"bf16:106 bf16:192 bf16:512 fp8:106 fp8:192 fp8:512"}; PAIRS=${PAIRS:-7}
[[ $OUT == "$RT/evidence/"* && ! -e $OUT ]] || { echo "BATCH bad_out"; exit 2; }
(cd "$B" && sha256sum -c SHA256SUMS --quiet) || { echo "BATCH bundle_sums_failed"; exit 2; }
mapfile -t ARM_LINES < <(grep -vE '^\s*(#|$)' "$ARMS_FILE")
ARMS=(); for l in "${ARM_LINES[@]}"; do ARMS+=("${l%% *}"); done
[[ " ${ARMS[*]} " == *" base "* ]] || { echo "BATCH no_base_arm"; exit 2; }
[[ $(printf '%s\n' "${ARMS[@]}" | sort | uniq -d | wc -l) == 0 ]] || { echo "BATCH duplicate_arm"; exit 2; }
for l in "${ARM_LINES[@]}"; do for kv in ${l#* }; do [[ $l == base ]] && break
    [[ $kv =~ ^MESH_SPECIALIZE_[A-Z0-9_]+=[A-Za-z0-9_.,-]+$ ]] || { echo "BATCH bad_env $kv"; exit 2; }; done; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9 || { echo "BATCH lock_busy"; exit 2; }
gpu_apps() { nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -c . || true; }
[[ $(gpu_apps) == 0 ]] || { echo "BATCH gpu_busy"; exit 3; }
mkdir "$OUT"; cp "$B/SHA256SUMS" "$OUT/bundle.sha256"; cp "$ARMS_FILE" "$OUT/arms.txt"
[[ -n ${CHECKS_FILE:-} ]] && cp "$CHECKS_FILE" "$OUT/checks.txt"
systemctl list-units --type=service --state=running --no-legend | awk '{print $1}' | sort > "$OUT/services-before.txt"
systemctl is-active comfyui-mcp > "$OUT/comfy-before.txt" 2>&1 || true
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export PATH="/opt/cuda/bin:/usr/bin:/bin:$PATH" CUDA_VISIBLE_DEVICES=0
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/tmp/cuda"; mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
SAN=/opt/cuda/compute-sanitizer/compute-sanitizer
fail=0
echo "BATCH start arms=${#ARMS[@]} [${ARMS[*]}] cells=[$CELLS] pairs=$PAIRS"

# Phase 1: operator checks (plain + three sanitizers), non-fatal per check so all are recorded.
if [[ -n ${CHECKS_FILE:-} ]]; then
    while read -r check; do [[ -z $check || $check == \#* ]] && continue
        # Plain repeats catch nondeterminism (the S2 defect failed 2 of 3 plain runs); all are recorded.
        for (( rep = 1; rep <= ${CHECK_REPEATS:-1}; rep++ )); do
            stem="$OUT/$check"; (( rep > 1 )) && stem="$OUT/$check-plain$rep"
            "$X" specialize "$check" --ptx "$P" --device 0 --output "$stem.json" > "$stem.log" 2>&1
            rc=$?; ok=$(jq -r '.all_passed' "$stem.json" 2>/dev/null); [[ $rc == 0 && $ok == true ]] || fail=1
            echo "BATCH op $check rep=$rep rc=$rc all_passed=$ok"
        done
        for tool in memcheck synccheck racecheck; do stem="$OUT/$check-$tool"
            "$SAN" --tool "$tool" --error-exitcode 3 --print-limit 20 "$X" specialize "$check" --ptx "$P" --device 0 \
                --output "$stem.json" > "$stem.log" 2>&1
            rc=$?; s=$(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$stem.log" | tail -1)
            ok=$(jq -r '.all_passed' "$stem.json" 2>/dev/null)
            echo "BATCH san $check $tool rc=$rc all_passed=$ok $s"
        done
    done < "$CHECKS_FILE"
fi

# Phase 2: model A/B over all arms.
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
python3 - "$RT/inputs/pg19-8k.txt" "$OUT" $CELLS <<'PY'
import pathlib, sys
tokens = pathlib.Path(sys.argv[1]).read_text().strip().split(',')
assert len(tokens) == 8192 and all(t.strip().isdigit() for t in tokens)
for n in sorted({int(c.split(':')[1]) for c in sys.argv[3:]}):
    with open(f'{sys.argv[2]}/pg19-{n}.txt', 'x') as output:
        output.write(','.join(tokens[:n]) + '\n')
PY
sha256sum "$X" "$P" "$ARTIFACT" "$RT/inputs/pg19-8k.txt" "$OUT"/pg19-*.txt "$0" "$ARMS_FILE" > "$OUT/inputs.sha256"
printf 'kv\tlength\tpair\tposition\tarm\tprefill_seconds\tdraft_prefill_seconds\tdecode_tokens_per_second\n' > "$OUT/samples.tsv"
arm_env() { for l in "${ARM_LINES[@]}"; do [[ ${l%% *} == "$1" ]] || continue
    [[ $l == base ]] && { echo AB_ARM=base; return; }; tr ' ' '\n' <<< "${l#* }"; return; done; }
n=${#ARMS[@]}
for cell in $CELLS; do IFS=: read -r kv length <<< "$cell"
    for (( pair = 0; pair < PAIRS; pair++ )); do
        for (( position = 0; position < n; position++ )); do
            arm=${ARMS[$(( (pair + position) % n ))]}; stem="$OUT/$kv-$length-pair$pair-$position-$arm"
            mapfile -t extra < <(arm_env "$arm")
            env "${extra[@]}" MESH_SPECIALIZE_KV_DTYPE=$kv "$X" specialize qwen-model-bench \
                --artifact "$ARTIFACT" --tokens "@$OUT/pg19-$length.txt" --output-tokens 64 --repetitions 1 \
                --ptx "$P" --device 0 --output "$stem.json" --capacity 40960 > "$stem.log" 2>&1
            jq -e --argjson length "$length" '.completed == true and .configured_capacity == 40960 and
                (.prompt_token_ids | length) == $length and (.repetitions[0].generated_token_ids | length) == 64' \
                "$stem.json" > "$stem.admission.txt" 2>&1 || fail=1
            jq -r --arg s "$kv" --arg l "$length" --arg p "$pair" --arg o "$position" --arg m "$arm" \
                '.repetitions[0] | [$s,$l,$p,$o,$m,.prefill_seconds,.draft_prefill_seconds,.decode_tokens_per_second] | @tsv' \
                "$stem.json" >> "$OUT/samples.tsv" 2>/dev/null
        done
        python3 - "$OUT" "$kv" "$length" "$pair" > "$OUT/$kv-$length-pair$pair.identity.json" <<'PY'
import glob, json, re, sys
out, kv, length, pair = sys.argv[1:]
arms = {}
for path in sorted(glob.glob(f"{out}/{kv}-{length}-pair{pair}-*.json")):
    m = re.fullmatch(rf"{re.escape(out)}/{kv}-{length}-pair{pair}-\d+-(.+)\.json", path)
    if not m: continue
    try: report = json.load(open(path))
    except Exception: arms[m.group(1)] = None; continue
    arms[m.group(1)] = (report.get("prompt_token_ids"), (report.get("repetitions") or [{}])[0].get("generated_token_ids"))
base = arms.get("base")
print(json.dumps({arm: {"prompt_equal": bool(ids and base and ids[0] == base[0]),
                        "generated_equal": bool(ids and base and ids[1] == base[1])} for arm, ids in arms.items()},
                 sort_keys=True))
PY
        jq -e 'all(.[]; .prompt_equal and .generated_equal)' "$OUT/$kv-$length-pair$pair.identity.json" > /dev/null || fail=1
        echo "BATCH ab $kv $length $pair $(jq -c 'to_entries | map(select((.value.prompt_equal and .value.generated_equal) | not) | .key)' "$OUT/$kv-$length-pair$pair.identity.json")"
    done
done
[[ $(gpu_apps) == 0 ]] || fail=1
systemctl list-units --type=service --state=running --no-legend | awk '{print $1}' | sort > "$OUT/services-after.txt"
systemctl is-active comfyui-mcp > "$OUT/comfy-after.txt" 2>&1 || true
cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || fail=1
cmp -s "$OUT/comfy-before.txt" "$OUT/comfy-after.txt" || fail=1
rm -rf "$OUT/tmp"
sums=$(mktemp "$OUT/.sums.XXXXXX")
(cd "$OUT" && find . -type f ! -name '.sums.*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$sums"
mv "$sums" "$OUT/SHA256SUMS"
echo "BATCH_DONE fail=$fail"
exit $fail
