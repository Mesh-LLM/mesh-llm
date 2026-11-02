#!/usr/bin/env bash
# Verdicts have no launch dump; separate memcheck inventories establish dispatch.
# Inventory does not prove instrumentation of each separate verdict tool.
set -euo pipefail
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
BUNDLE="$ROOT/final-bundle-61d5e2a4f1"
RECEIPT=/data/parity4-evidence-20261025/final-parity-5e82392666/parity-run/receipts/bf16-off-2048/pair0-ours/measured.json
KERNEL=fp8_a16_sliced_t16_w4s1
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
(cd "$BUNDLE"; sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums.log"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on MESH_SPECIALIZE_KV_DTYPE=fp8
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
sha256sum "$0" "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RECEIPT" > "$OUT/inputs.sha256"
run_san() {
    local label=$1 tool=$2 rc=0
    shift 2
    local command=(/opt/cuda/bin/compute-sanitizer --tool "$tool"
        --kernel-name "kns=$KERNEL" --error-exitcode 3
        --print-limit 0 --show-backtrace no --log-file "$OUT/$label.sanitizer.log"
        "$@" "$BUNDLE/xtask" specialize qwen-model-bench
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
        --tokens "@$OUT/p$rows.txt" --output-tokens 4 --repetitions 1
        --ptx "$BUNDLE/probes.ptx" --device 0
        --output "$OUT/$label.json" --capacity 40960)
    printf '%q ' "${command[@]}" > "$OUT/$label.command"
    printf '\n' >> "$OUT/$label.command"
    timeout --kill-after=30s 7200 "${command[@]}" > "$OUT/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$label.exit-code"
}
for rows in 9 10 6 7 8; do
    jq -er --argjson n "$rows" '.prompt_token_ids[:$n] | if length == $n then map(tostring)|join(",") else error("short prompt") end' "$RECEIPT" > "$OUT/p$rows.txt"
    # One separate inventory per row, same filter, PTX, selectors and workload.
    run_san "$rows-coverage" memcheck --dump-kernel-launches
    for check in memcheck synccheck racecheck; do
        printf 'GDN_SAN_START rows=%s tool=%s\n' "$rows" "$check"
        run_san "$rows-$check" "$check"
        python3 - "$OUT" "$rows" "$check" "$KERNEL" <<'PY'
import json
import pathlib
import re
import sys
out, rows, tool, kernel = sys.argv[1:]
out = pathlib.Path(out)
label = f'{rows}-{tool}'
coverage = f'{rows}-coverage'
def need(ok, why):
    if not ok:
        raise SystemExit(why)
diagnostic = r'(?im)^=========\s+(?:Invalid\b|Uninitialized\b|Misaligned\b|Race reported\b|Potential\b|Barrier error\b|Divergent\b|Fatal\b|Error\b(?! SUMMARY)|WARNING\b)'
text = (out/f'{label}.sanitizer.log').read_text()
need((out/f'{label}.exit-code').read_text().strip() == '0', 'nonzero verdict exit')
need(not re.search(diagnostic, text), 'real verdict diagnostic')
summary = (r'RACECHECK SUMMARY:\s+0 hazards displayed \(0 errors, 0 warnings\)'
           if tool == 'racecheck' else r'ERROR SUMMARY:\s+0 errors\b')
need(bool(re.search(summary, text)), 'missing clean verdict summary')
need(not re.search(r'(?:ERROR SUMMARY:\s*[1-9][0-9,]* errors|RACECHECK SUMMARY:\s*[1-9][0-9,]* hazards)', text), 'nonzero verdict summary')
need('========= Launch #' not in text, 'dump in verdict')
report = json.loads((out/f'{label}.json').read_text())
need(report.get('completed') is True, 'incomplete verdict workload')
selected = report.get('execution', {}).get('stream_forward', {}).get('fp8_prefill_sliced', {}).get('selected', {}).get(kernel, 0)
need(type(selected) is int and selected > 0, 'no positive dispatch report')
cov = json.loads((out/f'{coverage}.json').read_text())
need(cov.get('completed') is True, 'incomplete coverage workload')
route = lambda r: r.get('execution', {}).get('stream_forward', {}).get('fp8_prefill_sliced')
need(route(cov) == route(report), 'coverage dispatch mismatch')
for field in ('benchmark_selectors', 'prompt_token_ids', 'configured_capacity', 'fixed_output_tokens',
              'executable_sha256', 'ptx_sha256', 'device'):
    need(field in report and field in cov and cov[field] == report[field], 'coverage input mismatch: ' + field)
rc = (out/f'{coverage}.exit-code').read_text().strip()
need(rc in ('0','3'), 'bad coverage exit')
text = (out/f'{coverage}.sanitizer.log').read_text()
need(not re.search(diagnostic, text), 'real coverage diagnostic')
active = False
count = total = 0
for line in text.splitlines():
    if line.startswith('========= Launch #'):
        total += 1
        active = 'filtered' not in line.lower()
    match = re.match(r'^=========   Kernel:\s+(\S+)', line)
    if active and match and match[1] == kernel:
        count += 1
need(total > 0 and count > 0, 'no instrumented target coverage')
summaries = re.findall(r'ERROR SUMMARY:\s+([0-9,]+) errors\b', text)
need(len(summaries) == 1, 'missing coverage summary')
errors = int(summaries[0].replace(',',''))
need((rc == '0' and errors == 0) or (rc == '3' and errors == total), 'coverage error accounting mismatch')
(out/f'{label}-validation.json').write_text(json.dumps({
    'verdict_tool':tool,'verdict_exit':0,'verdict_clean':True,
    'positive_dispatch':selected,'inventory_target_launches':count,
    'inventory_global_launches':total,'inventory_exit':int(rc),
    'coverage_scope':'separate memcheck inventory, same filter/configuration; not proof of each verdict tool instrumentation',
    'inventory_is_clean_verdict':False}, indent=2)+'\n')
print(f'GDN_SAN_PASS rows={rows} tool={tool} inventory_target={count}')
PY
    done
done
sha256sum "$0" "$OUT"/p*.txt "$OUT"/*.json "$OUT"/*.log "$OUT"/*.exit-code "$OUT"/*.command > "$OUT/evidence.sha256"
printf 'GDN_SAN_DONE\n'
