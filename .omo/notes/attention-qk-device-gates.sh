#!/usr/bin/env bash
# Parent-run only. No model/timing qualification.
# QK_ORACLE_XTASK=/validated/xtask RUNNER_E=/reviewed/overlay bash script RT NEW_OUT
set -euo pipefail
[[ $# == 2 ]] || { printf 'usage: QK_ORACLE_XTASK=/validated/xtask RUNNER_E=/reviewed/overlay bash %s RT NEW_OUT\n' "$0" >&2; exit 2; }
RT=$(realpath -e "$1")
DEST=$2
E=${RUNNER_E:?reviewed read-only runner overlay required}
X=${QK_ORACLE_XTASK:?absolute validated oracle xtask path required}
ROW_TIMEOUT=${ROW_TIMEOUT:-14400}
QK_OPERATOR_ONLY=${QK_OPERATOR_ONLY:-0}
[[ $ROW_TIMEOUT =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $QK_OPERATOR_ONLY == 0 || $QK_OPERATOR_ONLY == 1 ]] || exit 2
[[ $DEST == /* && $E == /* && $X == /* ]] || exit 2
E=$(realpath -e "$E")
X=$(realpath -e "$X")
# Resolve the existing parent to reject traversal/symlink escapes from RT/evidence.
PARENT=$(realpath -e "$(dirname "$DEST")")
EVIDENCE=$(realpath -e "$RT/evidence")
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || exit 2
DEST="$PARENT/$(basename "$DEST")"
[[ $(basename "$DEST") != . && $(basename "$DEST") != .. ]] || exit 2
[[ ! -e $DEST && ! -L $DEST ]] || { printf 'refusing existing OUT: %s\n' "$DEST" >&2; exit 2; }
SCRIPT=$(realpath -e "$0")
OLD="$RT/attention-bundle-d712954489/probes.ptx"
NEW="$RT/qk-source-d712-address/out/candidate.ptx"
SAN=/opt/cuda/bin/compute-sanitizer
test -x "$X"; test -s "$OLD"; test -s "$NEW"; test -x "$SAN"
test -r "$E/run-qualification.sh"
# Sourcing defines helpers; the reviewed runner's main guard must remain intact.
# shellcheck source=/dev/null
source "$E/run-qualification.sh"
OUT=$DEST
for helper in snapshot_environment clear_specialize_environment sanitizer_passed; do
    declare -F "$helper" >/dev/null
done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x -w 86400 9
[[ ! -e $OUT && ! -L $OUT ]] || exit 2
umask 077
mkdir "$OUT"
observed=0
finish_qk() {
    local rc=$? post=0
    trap - EXIT
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || post=1
        cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || post=1
        cmp -s "$OUT/comfy-before.txt" "$OUT/comfy-after.txt" || post=1
    fi
    sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-postcheck.log" 2>&1 || post=1
    [[ $post == 0 || $rc != 0 ]] || rc=2
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    # Preserve all raw reports/logs and their hashes, including failure paths.
    python3 - "$OUT" <<'PY'
import hashlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
files = sorted(p for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
with (root / 'SHA256SUMS').open('w') as manifest:
    for p in files:
        manifest.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n')
PY
    exit "$rc"
}
sha256sum "$SCRIPT" "$X" "$OLD" "$NEW" "$E/run-qualification.sh" "$SAN" > "$OUT/inputs.sha256"
printf 'oracle_xtask=%s\nrow_timeout_seconds=%s\n' "$X" "$ROW_TIMEOUT" > "$OUT/invocation.txt"
trap finish_qk EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
clear_specialize_environment
# Also remove any non-specialize Mesh settings inherited from a parent shell.
for key in ${!MESH_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
export PYTHONPYCACHEPREFIX="$OUT/python-cache"
# Explicit allowlist only: never persist the full inherited environment.
{
    for key in ${!MESH_SPECIALIZE_@}; do printf '%s=%s\n' "$key" "${!key}"; done
    for key in CUDA_VISIBLE_DEVICES TMPDIR TMP TEMP CUDA_CACHE_PATH XDG_CACHE_HOME PYTHONPYCACHEPREFIX HOME PATH; do
        printf '%s=%s\n' "$key" "${!key}"
    done
} | LC_ALL=C sort > "$OUT/environment.txt"
"$SAN" --version > "$OUT/sanitizer-version.txt" 2>&1
run_qk() {
    local label=$1 rc=0
    shift
    printf '%q ' "$@" > "$OUT/$label.command"
    printf '\n' >> "$OUT/$label.command"
    timeout --kill-after=30s "$ROW_TIMEOUT" "$@" > "$OUT/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$label.exit-code"
    # Preserve actual exit code; caller validates it explicitly.
}
validate_dual() {
    python3 - "$OUT/$1.json" "$OLD" "$NEW" <<'PY'
import hashlib
import itertools
import json
import math
import pathlib
import sys
r = json.loads(pathlib.Path(sys.argv[1]).read_text())
def need(ok, why):
    if not ok:
        raise SystemExit(why)
def finite(value):
    return type(value) in (int, float) and math.isfinite(value)
need(r.get('all_passed') is True and r.get('kind') == 'prefill-attn-dual-module', 'dual verdict/kind')
for arm, path in [('control', sys.argv[2]), ('candidate', sys.argv[3])]:
    need(r['modules'][arm]['ptx_sha256'] == hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(), 'PTX hash mismatch')
need(r.get('control_ptx_path') == sys.argv[2] and r.get('candidate_ptx_path') == sys.argv[3], 'PTX path mismatch')
merges = {
 'attention_prompt_fp8_mma_v2_k_rotated': 'attention_prompt_fp8_mma_v2_merge',
 'attention_prompt_fp8_mma_v3_k_rotated': 'attention_prompt_fp8_mma_v3_merge',
 'attention_prompt_fp8_mma_v3_k_rotated_vio': 'attention_prompt_fp8_mma_v3_merge',
}
entries = r.get('entries', [])
need(len(entries) == 3 and {e['kernel'] for e in entries} == set(merges), 'entry set/count')
expected = set(itertools.product([9,64,127,128,129,513,2048], [0,2047,8191,30719], [False,True]))
for e in entries:
    need(e.get('all_passed') is True and e.get('spill_free') is True, 'entry verdict/spill')
    need(e.get('merge') == merges[e['kernel']], 'wrong merge')
    resources = e.get('resources', [])
    need(len(resources) == 4, 'resource count')
    need({(x['module'], x['kernel']) for x in resources} == set(itertools.product(['frozen_old','candidate'], [e['kernel'],e['merge']])), 'resource provenance')
    need(all(x['resources'].get('local_bytes') == 0 for x in resources), 'nonzero local bytes')
    cases = e.get('cases', [])
    need(len(cases) == 56 and {(c['rows'],c['past'],c['zero_queries']) for c in cases} == expected, 'case matrix')
    for c in cases:
        need(c.get('all_passed') is True and c.get('append_status_ok') is True, 'case verdict')
        parts = c.get('partitions', [])
        want = {1, c['selected_splits'], 8}
        need(len(parts) == len(want) and {p['splits'] for p in parts} == want, 'split coverage')
        for p in parts:
            need(all(p.get(k) is True for k in ['all_passed','guards_intact','inputs_immutable','inactive_work_untouched','write_complete']), 'partition guards/immutable/writes')
            need(p['work']['bytes'] == p['splits'] * c['rows'] * 24 * 258 * 4, 'active work extent')
            need(p['output']['bytes'] == c['rows'] * 24 * 256 * 2, 'output extent')
            need(p['raw']['bytes'] == c['rows'] * 24 * 256 * 4, 'raw extent')
            for plane in ['work','output','raw']:
                v = p[plane]
                need(v.get('all_passed') is True and v.get('same_length') is True and v.get('mismatched_bytes') == 0 and type(v.get('bytes')) is int and v['bytes'] > 0, 'nonexact/empty plane')
            for arm in ['control_host_fp64','candidate_host_fp64']:
                h = p[arm]
                need(h.get('all_passed') is True and h.get('finite') is True and h.get('repeat_and_null_raw') is True, 'FP64/repeat verdict')
                need(all(h.get(k) is True for k in ['guards_intact','inputs_immutable','inactive_work_untouched','write_complete']), 'FP64 launch guards/writes')
                poison = 165 if arm == 'control_host_fp64' else 90
                need(h.get('launches') == [{'poison':poison,'raw':True},{'poison':poison^255,'raw':True},{'poison':poison,'raw':False},{'poison':poison^255,'raw':False}], 'fresh-poison launch modes')
                for k, limit in [('max_abs',.02),('mean_abs',.002),('bf16_max_abs',.02),('bf16_mean_abs',.002)]:
                    need(finite(h.get(k)) and 0 <= h[k] <= limit, 'FP64 finite/limit')
print('DUAL_168_CASE_PASS: exact planes, guards, immutable inputs, both FP64 arms, resources')
PY
}
DUAL=("$X" specialize prefill-attn-vector-io-check --ptx "$NEW" --device 0)
run_qk dual "${DUAL[@]}" --output "$OUT/dual.json" --control-ptx "$OLD"
[[ $(< "$OUT/dual.exit-code") == 0 ]]
validate_dual dual > "$OUT/dual-validation.log" 2>&1
run_qk default "${DUAL[@]}" --output "$OUT/default.json"
[[ $(< "$OUT/default.exit-code") == 0 ]]
python3 - "$OUT/default.json" "$NEW" > "$OUT/default-validation.log" <<'PY'
import hashlib
import json
import pathlib
import sys
r = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert r['all_passed'] is True and r['spill_free'] is True
assert r['control'] == 'attention_prompt_fp8_mma_v3_k_rotated'
assert r['candidate'] == 'attention_prompt_fp8_mma_v3_k_rotated_vio'
assert len(r['cases']) == 16 and all(c['all_passed'] is True for c in r['cases'])
assert r['ptx_sha256'] == hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()
print('DEFAULT_SANITY_PASS; synthetic timing fields are not a timing/model claim')
PY
if [[ $QK_OPERATOR_ONLY == 1 ]]; then
    printf 'QK_OPERATOR_ONLY_PASS out=%s; sanitizers and model performance remain unrun\n' "$OUT"
    exit 0
fi
# Use established kns substring grammar from the reviewed safety scripts, not kne.
# The v3 substring also matches VIO; one v3 filter covers both without duplicate
# inclusion. Neither substring matches a merge entry. Coverage still checks all 3.
FILTERS=(
    --kernel-name kns=attention_prompt_fp8_mma_v2_k_rotated
    --kernel-name kns=attention_prompt_fp8_mma_v3_k_rotated
)
for tool in memcheck synccheck racecheck; do
    label="dual-$tool"
    # Verdict runs NEVER use dump-kernel-launches, especially racecheck.
    run_qk "$label" "$SAN" --tool "$tool" "${FILTERS[@]}" --error-exitcode 3 \
        --print-limit 0 --show-backtrace no --log-file "$OUT/$label.sanitizer.log" \
        "${DUAL[@]}" --output "$OUT/$label.json" --control-ptx "$OLD"
    [[ $(< "$OUT/$label.exit-code") == 0 ]]
    sanitizer_passed "$tool" "$OUT/$label.sanitizer.log"
    validate_dual "$label" > "$OUT/$label-validation.log" 2>&1
done
# Separate inventory only. A clean dump may return 3 due to dump/error-exitcode
# interaction; that exception is NEVER applied to the three verdict runs above.
run_qk coverage "$SAN" --tool memcheck "${FILTERS[@]}" --error-exitcode 3 \
    --dump-kernel-launches --print-limit 0 --show-backtrace no \
    --log-file "$OUT/coverage.sanitizer.log" \
    "${DUAL[@]}" --output "$OUT/coverage.json" --control-ptx "$OLD"
coverage_rc=$(< "$OUT/coverage.exit-code")
[[ $coverage_rc == 0 || $coverage_rc == 3 ]]
validate_dual coverage > "$OUT/coverage-validation.log" 2>&1
python3 - "$OUT" <<'PY'
import collections
import json
import pathlib
import re
import sys
out = pathlib.Path(sys.argv[1])
text = (out/'coverage.sanitizer.log').read_text()
if re.search(r'(?im)^=========\s+(?:Invalid\b|Uninitialized\b|Misaligned\b|Fatal\b|Error\b(?! SUMMARY)|WARNING\b)', text):
    raise SystemExit('explicit coverage diagnostic')
counts = collections.Counter()
active = False
launches = 0
for line in text.splitlines():
    if line.startswith('========= Launch #'):
        launches += 1
        active = 'filtered' not in line.lower()
    m = re.match(r'^=========   Kernel:\s+(\S+)', line)
    if active and m:
        counts[m[1]] += 1
names = ['attention_prompt_fp8_mma_v2_k_rotated', 'attention_prompt_fp8_mma_v3_k_rotated', 'attention_prompt_fp8_mma_v3_k_rotated_vio']
if not launches or any(counts[n] == 0 for n in names):
    raise SystemExit('missing nonzero instrumented producer-symbol coverage')
if any(name not in names for name in counts):
    raise SystemExit('unexpected instrumented symbol outside producer set')
summaries = re.findall(r'ERROR SUMMARY:\s+([0-9,]+) errors\b', text)
rc = (out/'coverage.exit-code').read_text().strip()
if len(summaries) != 1 or not (
    (rc == '0' and int(summaries[0].replace(',', '')) == 0)
    or (rc == '3' and int(summaries[0].replace(',', '')) == launches)
):
    raise SystemExit('coverage dump accounting mismatch')
report = {'symbol_counts': {n:counts[n] for n in names}, 'launch_records': launches,
 'scope':'separate memcheck dump inventory; not racecheck verdict',
 'per_module_instrumentation_verified':False,
 'limitation':'Same names in two modules: symbol counts cannot distinguish frozen/candidate instrumentation. No paired-module coverage claim.',
 'operator':'dual-module 168-case exact oracle and three clean sanitizer verdict processes required separately',
 'qualification':'operator/sanitizer evidence collected; per-module instrumentation coverage remains unproven; no model/timing claim'}
(out/'coverage.json.summary').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
PY
sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-final-check.log"
printf 'QK_DEVICE_GATES_COLLECTED out=%s per_module_instrumentation=UNPROVEN no_model_or_timing_claim\n' "$OUT"
