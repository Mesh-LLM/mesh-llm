#!/usr/bin/env bash
# Evidence adjudication only. Does not execute or qualify the runtime.
set -euo pipefail
[[ $# == 1 && -d $1 ]] || { echo 'usage: bash verify-techniques.sh ROOT' >&2; exit 2; }
command -v jq >/dev/null
root=$(cd "$1" && pwd -P)
here=$(cd "$(dirname "$0")" && pwd -P)
output=$root/technique-report.json
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sha() { shasum -a 256 < "$1" | awk '{print $1}'; }
inventory='[
 {"mechanism":"Draft FC","checks":["operator","resources","throughput"]},
 {"mechanism":"Prompt attention","checks":["numerics","long-quality","safety","throughput"]},
 {"mechanism":"Quantization","checks":["operator","long-quality","throughput"]},
 {"mechanism":"Prefill normalization","checks":["operator","resources","throughput"]},
 {"mechanism":"GDN normalization/gating","checks":["default-selection","long-quality","continuation","safety"]},
 {"mechanism":"GDN convolution precision","checks":["operator","t2-t3-application","long-quality","safety","throughput"]},
 {"mechanism":"GDN recurrence/recovery","checks":["ordinary-speculative-identity","verify-fold-teacher","failure-cleanup"]},
 {"mechanism":"Verify projections","checks":["pinned-shapes","resources","numerics","throughput"]},
 {"mechanism":"Graph/device control","checks":["graph-eager","rejection","eos","interleaving","safety"]},
 {"mechanism":"Session initialization/reuse","checks":["fresh-poison","retained-fused","capacity","failure-cleanup","interleaving","safety"]},
 {"mechanism":"Scheduler/executor","checks":["lifecycle","cancellation","fairness","admission","drain"]},
 {"mechanism":"Context/cache ownership","checks":["memory","lifetime","replay-ownership","throughput"]},
 {"mechanism":"Prefix reuse","checks":["identity-bound-restore","suffix-continuation","eviction","in-flight-retirement"]},
 {"mechanism":"Sampling","checks":["seeded-filtering-penalties","determinism","target-distribution","speculative-acceptance"]},
 {"mechanism":"Benchmark semantics","checks":["raw-input-ids","call-return","capacity","matched-head","kernel-attribution"]}
]'
errors='[]'
error() { errors=$(jq -cn --argjson e "$errors" --arg m "$1" '$e+[$m]'); }
# Paths are absolute or ROOT-relative, never relative to the invoking cwd.
# Hash stdin, not a filename printed by shasum (which may contain spaces).
bind() {
    local ref=$1 path digest
    path=$(jq -er '.path | select(type=="string" and length>0 and (test("[\\n\\r\\t]")|not))' <<< "$ref") || return 1
    digest=$(jq -er '.sha256 | select(type=="string" and test("^[0-9a-f]{64}$"))' <<< "$ref") || return 1
    [[ $path == /* ]] || path=$root/$path
    [[ -f $path && -r $path && $(sha "$path") == "$digest" ]] || return 1
    printf '%s\n' "$path"
}
input=$root/technique-evidence.json
if [[ ! -f $input ]] || ! jq -e 'type=="object"' "$input" > /dev/null 2>&1; then
    error 'missing or malformed technique-evidence.json'
    printf '{}\n' > "$work/input"
else
    cp "$input" "$work/input"
fi
pin=2c94555b8a74c3feff25df8a50b767c22961e559
model=74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82
if ! jq -e --arg pin "$pin" --arg model "$model" --argjson inv "$inventory" '
 .schema=="ninfer-technique-evidence-v1" and .reference_head==$pin and .model_sha256==$model
 and (.rows|type)=="array" and (.rows|length)==15
 and all(.rows[]; type=="object")
 and ([.rows[].mechanism]|sort)==([$inv[].mechanism]|sort)
' "$work/input" >/dev/null 2>&1; then
    error 'wrong schema, pin, model or literal 15-row inventory'
    printf '{}\n' > "$work/input"
fi
if ! jq -e --arg pin "$pin" --arg model "$model" '
 .schema=="ninfer-parity-reference-contract-v2" and .reference_head==$pin and .model_sha256==$model
' "$here/reference-contract.json" >/dev/null; then error 'checked-in reference contract disagrees'; fi

parity_ref=$(jq -c '.parity.report' "$work/input")
parity_path=''
if ! parity_path=$(bind "$parity_ref"); then
    error 'missing or digest-mismatched final Rust parity report'
else
    if ! jq -e '
      .schema=="ninfer-parity-v2" and .claim=="final-engine-parity" and .verdict=="PASS"
      and .statistics_verified==true and .incomplete==[] and .failures==[]
      and ([.metrics[]|select(.gating==true)]|length)==175
      and ([.metrics[]|select(.gating==true)|[.cell.profile,.cell.input_tokens,.metric]]|unique|length)==175
      and all(.metrics[]|select(.gating==true); .verdict=="PASS" and
        (.cost_point|type)=="number" and .cost_point>0 and .cost_point<=1)
      and ([.metrics[]|select(.gating==true)|.cell.profile]|unique|sort)==(["bf16-off","bf16-mtp1","bf16-mtp4","fp8-off","fp8-mtp1","fp8-mtp4","fastest"]|sort)
      and ([.metrics[]|select(.gating==true)|.cell.input_tokens]|unique)==[106,512,2048,8192,32767]
      and ([.metrics[]|select(.gating==true)|.metric]|unique|sort)==(["request_wall_ns","peak_memory_bytes","target_prefill_ms","decode_tok_s","full_request_ms"]|sort)
    ' "$parity_path" >/dev/null; then error 'Rust parity report is not a complete passing final matrix'; fi
fi
manifest_path=''
if ! manifest_path=$(bind "$(jq -c '.parity.manifest' "$work/input")"); then
    error 'missing or digest-mismatched parity manifest'
else
    if ! jq -e --arg pin "$pin" --arg model "$model" '
      .schema=="ninfer-parity-v2" and .claim=="final-engine-parity" and .pairs==7
      and .builds.ninfer.source_revision==$pin
      and .builds.ninfer.model_sha256==$model and .builds.ours.model_sha256==$model
    ' "$manifest_path" >/dev/null; then error 'parity manifest pin/model/claim mismatch'; fi
fi
for kind in samples quality; do
    if ! bind "$(jq -c --arg k "$kind" '.parity[$k]' "$work/input")" >/dev/null; then
        error "missing or digest-mismatched parity $kind"
    fi
done
printf '' > "$work/rows"
for index in {0..14}; do
    spec=$(jq -c ".[$index]" <<< "$inventory")
    name=$(jq -r '.mechanism' <<< "$spec")
    row=$(jq -c --arg name "$name" '[.rows[]? | select(.mechanism==$name)] | if length==1 then .[0] else {} end' "$work/input")
    row_errors='[]'
    row_error() { row_errors=$(jq -cn --argjson e "$row_errors" --arg m "$1" '$e+[$m]'); }
    if ! jq -e '.status=="matched" or .status=="superior"' <<< "$row" >/dev/null; then row_error 'row not matched/superior'; fi
    if ! jq -e '(.implementation|type)=="array" and (.implementation|length)>0 and
        all(.implementation[]; (.symbol|type)=="string" and (.symbol|length)>0)' <<< "$row" >/dev/null; then
        row_error 'missing source-backed implementation'
    fi
    while IFS= read -r source; do
        if ! bind "$source" >/dev/null; then row_error 'missing or altered implementation bytes'; fi
    done < <(jq -c '.implementation[]?' <<< "$row")
    live_path=''
    if ! live_path=$(bind "$(jq -c '.runtime' <<< "$row")"); then
        row_error 'missing or altered independent live comparison report'
    elif ! jq -e --arg name "$name" --arg pin "$pin" --arg model "$model" \
        --argjson spec "$spec" --argjson row "$row" --argjson parity "$parity_ref" '
        def positive: type=="number" and .>0 and floor==.;
        .schema=="ninfer-technique-runtime-v1" and .mechanism==$name
        and .reference_head==$pin and .model_sha256==$model
        and .parity_report_sha256==$parity.sha256
        and .completed==true and .exit_code==0 and .result==$row.status
        and .implementation==$row.implementation
        and (.oracle.path|type)=="string" and (.oracle.sha256|type)=="string"
        and (.runs|length)==2 and ([.runs[].side]|sort)==["ninfer","ours"]
        and ([.runs[].process_id]|unique|length)==2
        and ([.runs[].raw_report.sha256]|unique|length)==2
        and all(.runs[]; (.process_id|type)=="string" and (.process_id|length)>0
          and .completed==true and .exit_code==0 and (.dispatch_count|positive)
          and (.observed_cases|positive))
        and ([.checks[].name]|sort)==($spec.checks|sort)
        and all(.checks[]; .passed==true and (.ours_observations|positive)
          and (.ninfer_observations|positive) and (.max_error|type)=="number"
          and (.error_bound|type)=="number" and .max_error>=0
          and .error_bound>=0 and .max_error<=.error_bound
          and (.cost_ratio|type)=="number" and .cost_ratio>0 and .cost_ratio<=1)
        and (if .result=="superior" then any(.checks[]; .cost_ratio<1) else true end)
    ' "$live_path" >/dev/null 2>&1; then
        row_error 'live report identity, observed counters, obligations or comparison result mismatch'
    else
        if ! jq -e --argjson expected "$(jq -c '.parity' "$work/input")" \
            '.parity_inputs==$expected' "$live_path" >/dev/null; then
            row_error 'runtime comparison is bound to different parity inputs/result'
        fi
        oracle=$(jq -c '.oracle' "$live_path")
        if ! bind "$oracle" >/dev/null; then row_error 'missing or altered independent oracle source'; fi
        if ! jq -e --argjson oracle "$oracle" 'all(.implementation[]; .sha256!=$oracle.sha256)' <<< "$row" >/dev/null; then
            row_error 'implementation cannot serve as its own oracle'
        fi
        while IFS= read -r raw; do
            if ! bind "$raw" >/dev/null; then row_error 'missing or altered raw runtime observation'; fi
        done < <(jq -c '.runs[].raw_report' "$live_path")
    fi
    jq -cn --arg mechanism "$name" --argjson errors "$row_errors" --argjson row "$row" \
      '{mechanism:$mechanism,status:($row.status//"not-run"),complete:($errors==[]),errors:$errors}' >> "$work/rows"
done
jq -sn --argjson errors "$errors" --arg pin "$pin" --arg model "$model" \
    --arg contract "$(sha "$here/reference-contract.json")" --slurpfile rows "$work/rows" \
    '{schema:"ninfer-technique-report-v1",reference_head:$pin,model_sha256:$model,
      reference_contract_sha256:$contract,complete:($errors==[] and all($rows[]; .complete)),
      errors:$errors,rows:$rows}' > "$output"
jq -e '.complete==true' "$output" >/dev/null
