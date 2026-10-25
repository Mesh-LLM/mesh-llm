#!/usr/bin/env bash
# Synthetic fixtures exercise the checker, never runtime parity.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
root=$tmp/evidence
mkdir "$root"
sha() { shasum -a 256 < "$1" | awk '{print $1}'; }
ref() { jq -cn --arg path "$1" --arg sha256 "$(sha "$root/$1")" '{path:$path,sha256:$sha256}'; }
pin=2c94555b8a74c3feff25df8a50b767c22961e559
model=74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82
printf 'fixture implementation bytes\n' > "$root/source.rs"
printf 'independent fixture oracle bytes\n' > "$root/oracle.rs"
printf 'ours observed fixture bytes\n' > "$root/ours.raw"
printf 'ninfer observed fixture bytes\n' > "$root/ninfer.raw"
printf '[]\n' > "$root/samples.json"
printf '[]\n' > "$root/quality.json"
jq -n --arg pin "$pin" --arg model "$model" '{schema:"ninfer-parity-v2",claim:"final-engine-parity",pairs:7,
 builds:{ours:{model_sha256:$model},ninfer:{source_revision:$pin,model_sha256:$model}}}' > "$root/manifest.json"
jq -n '{schema:"ninfer-parity-v2",claim:"final-engine-parity",verdict:"PASS",statistics_verified:true,
 incomplete:[],failures:[],metrics:[
 ["bf16-off","bf16-mtp1","bf16-mtp4","fp8-off","fp8-mtp1","fp8-mtp4","fastest"][] as $p |
 [106,512,2048,8192,32767][] as $n |
 ["request_wall_ns","peak_memory_bytes","target_prefill_ms","decode_tok_s","full_request_ms"][] as $m |
 {cell:{profile:$p,input_tokens:$n},metric:$m,gating:true,cost_point:1,verdict:"PASS"}]}' > "$root/parity.json"
parity=$(jq -cn --argjson report "$(ref parity.json)" --argjson manifest "$(ref manifest.json)" \
 --argjson samples "$(ref samples.json)" --argjson quality "$(ref quality.json)" \
 '{report:$report,manifest:$manifest,samples:$samples,quality:$quality}')
implementation=$(jq -cn --argjson ref "$(ref source.rs)" '[$ref+{symbol:"fixture_dispatch"}]')
# Separate literal inventory, so accidentally dropping a production row fails.
specs='[
 ["Draft FC","operator resources throughput"],
 ["Prompt attention","numerics long-quality safety throughput"],
 ["Quantization","operator long-quality throughput"],
 ["Prefill normalization","operator resources throughput"],
 ["GDN normalization/gating","default-selection long-quality continuation safety"],
 ["GDN convolution precision","operator t2-t3-application long-quality safety throughput"],
 ["GDN recurrence/recovery","ordinary-speculative-identity verify-fold-teacher failure-cleanup"],
 ["Verify projections","pinned-shapes resources numerics throughput"],
 ["Graph/device control","graph-eager rejection eos interleaving safety"],
 ["Session initialization/reuse","fresh-poison retained-fused capacity failure-cleanup interleaving safety"],
 ["Scheduler/executor","lifecycle cancellation fairness admission drain"],
 ["Context/cache ownership","memory lifetime replay-ownership throughput"],
 ["Prefix reuse","identity-bound-restore suffix-continuation eviction in-flight-retirement"],
 ["Sampling","seeded-filtering-penalties determinism target-distribution speculative-acceptance"],
 ["Benchmark semantics","raw-input-ids call-return capacity matched-head kernel-attribution"]]'
printf '' > "$tmp/rows"
for i in {0..14}; do
    name=$(jq -r ".[$i][0]" <<< "$specs")
    checks=$(jq -c ".[$i][1]|split(\" \")" <<< "$specs")
    jq -n --arg name "$name" --arg pin "$pin" --arg model "$model" --argjson parity "$parity" \
      --argjson implementation "$implementation" --argjson oracle "$(ref oracle.rs)" \
      --argjson ours "$(ref ours.raw)" --argjson ninfer "$(ref ninfer.raw)" --argjson checks "$checks" '
      {schema:"ninfer-technique-runtime-v1",mechanism:$name,reference_head:$pin,model_sha256:$model,
       parity_report_sha256:$parity.report.sha256,parity_inputs:$parity,
       completed:true,exit_code:0,result:"matched",implementation:$implementation,oracle:$oracle,
       runs:[{side:"ours",process_id:"ours-fixture",completed:true,exit_code:0,dispatch_count:1,observed_cases:1,raw_report:$ours},
             {side:"ninfer",process_id:"ninfer-fixture",completed:true,exit_code:0,dispatch_count:1,observed_cases:1,raw_report:$ninfer}],
       checks:[$checks[]|{name:.,passed:true,ours_observations:1,ninfer_observations:1,max_error:0,error_bound:0,cost_ratio:1}]}' > "$root/live-$i.json"
    jq -cn --arg name "$name" --argjson implementation "$implementation" --argjson runtime "$(ref "live-$i.json")" \
      '{mechanism:$name,status:"matched",implementation:$implementation,runtime:$runtime}' >> "$tmp/rows"
done
jq -n --arg pin "$pin" --arg model "$model" --argjson parity "$parity" --slurpfile rows "$tmp/rows" \
 '{schema:"ninfer-technique-evidence-v1",reference_head:$pin,model_sha256:$model,parity:$parity,rows:$rows}' > "$root/technique-evidence.json"
cp "$root/technique-evidence.json" "$tmp/good.json"
cp "$root/live-0.json" "$tmp/live.json"
count=0
check() {
    local expected=$1 label=$2 rc=0
    bash "$here/verify-techniques.sh" "$root" > "$tmp/stdout" 2> "$tmp/stderr" || rc=$?
    if [[ $expected == pass ]]; then
        [[ $rc == 0 ]] && jq -e '.complete and (.rows|length==15)' "$root/technique-report.json" >/dev/null
    else
        [[ $rc == 1 ]] && jq -e '.complete==false and (.rows|length==15)' "$root/technique-report.json" >/dev/null
    fi || { echo "FAIL: $label (exit $rc)" >&2; exit 1; }
    count=$((count+1))
    printf 'ok %s - %s\n' "$count" "$label"
}
mutate() { jq "$1" "$tmp/good.json" > "$root/technique-evidence.json"; }
live_mutate() {
    jq "$1" "$tmp/live.json" > "$root/live-0.json"
    jq --argjson ref "$(ref live-0.json)" '.rows[0].runtime=$ref' "$tmp/good.json" > "$root/technique-evidence.json"
}
check pass 'complete synthetic evidence is structurally accepted, not qualified'
for expr in '.rows=[]' '.rows="invalid"' '.rows=[null]' '.rows|=.[1:]' '.rows[1]=.rows[0]' '.rows[0].mechanism="arbitrary"' \
 '.rows[0].implementation=[]' '.rows[0]|del(.runtime)' '.reference_head="wrong"' '.model_sha256="wrong"' \
 '.rows[0].status="source-only"' '.rows[0].status="inferior"' '.rows[0].status="not-run"' \
 '.parity.report.sha256=("0"*64)' '.parity.samples.path="missing"'; do
    mutate "$expr"; check fail "$expr"
done
for expr in '.runs[0].dispatch_count=0' '.runs[1].observed_cases=0' '.result="superior"' \
 '.reference_head="wrong"' '.model_sha256="wrong"' '.completed=false' '.checks=[]' \
 '.checks[0].passed=false' '.checks[0].cost_ratio=1.01' '.checks[0].max_error=1' \
 '.oracle=.implementation[0]' '.parity_report_sha256=("0"*64)' '.parity_inputs.report.path="other"' \
 '.runs[0].raw_report.path="missing"' '.runs[1].raw_report=.runs[0].raw_report'; do
    live_mutate "$expr"; check fail "live $expr"
done
cp "$tmp/live.json" "$root/live-0.json"
cp "$tmp/good.json" "$root/technique-evidence.json"
cp "$root/parity.json" "$tmp/parity.json"
for expr in '.verdict="FAIL"' '.claim="diagnostic-evidence-only"' '.statistics_verified=false' \
 '.metrics|=.[1:]' '.metrics[0].cost_point=1.01' '.metrics[0].cell.input_tokens=42'; do
    jq "$expr" "$tmp/parity.json" > "$root/parity.json"
    jq --argjson ref "$(ref parity.json)" '.parity.report=$ref' "$tmp/good.json" > "$root/technique-evidence.json"
    check fail "rehashed parity $expr"
done
cp "$tmp/parity.json" "$root/parity.json"
cp "$root/manifest.json" "$tmp/manifest.json"
for expr in '.builds.ninfer.source_revision="wrong"' '.builds.ours.model_sha256="wrong"'; do
    jq "$expr" "$tmp/manifest.json" > "$root/manifest.json"
    jq --argjson ref "$(ref manifest.json)" '.parity.manifest=$ref' "$tmp/good.json" > "$root/technique-evidence.json"
    check fail "rehashed manifest $expr"
done
cp "$tmp/manifest.json" "$root/manifest.json"
cp "$tmp/good.json" "$root/technique-evidence.json"
for file in source.rs live-0.json ours.raw oracle.rs parity.json manifest.json quality.json; do
    cp "$root/$file" "$tmp/restore"
    printf '\naltered\n' >> "$root/$file"
    check fail "altered $file bytes"
    cp "$tmp/restore" "$root/$file"
done
mv "$root/live-0.json" "$tmp/restore"
check fail 'missing live report'
mv "$tmp/restore" "$root/live-0.json"
mv "$root/source.rs" "$tmp/restore"
check fail 'missing implementation source'
mv "$tmp/restore" "$root/source.rs"
mv "$root/technique-evidence.json" "$tmp/restore"
check fail 'absent evidence writes complete false'
printf '{broken\n' > "$root/technique-evidence.json"
check fail 'malformed evidence writes complete false'
cp "$tmp/good.json" "$root/technique-evidence.json"
# Absolute immutable artifacts are allowed; relative paths still resolve at ROOT.
jq --arg path "$root/source.rs" '.rows[].implementation[0].path=$path' "$tmp/good.json" > "$root/technique-evidence.json"
check fail 'changed implementation binding without matching live identity'
cp "$tmp/good.json" "$root/technique-evidence.json"
# Bind an external absolute archive path using the same real immutable bytes.
jq --arg path "$root/oracle.rs" '.oracle.path=$path' "$tmp/live.json" > "$root/live-0.json"
jq --argjson ref "$(ref live-0.json)" '.rows[0].runtime=$ref' "$tmp/good.json" > "$root/technique-evidence.json"
check pass 'absolute immutable oracle path'
cp "$tmp/live.json" "$root/live-0.json"
cp "$tmp/good.json" "$root/technique-evidence.json"
(cd / && bash "$here/verify-techniques.sh" "$root")
count=$((count+1)); printf 'ok %s - ROOT paths ignore caller cwd\n' "$count"
printf 'PASS: %s deterministic checker tests; no runtime parity established\n' "$count"
