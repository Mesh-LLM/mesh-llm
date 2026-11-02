#!/usr/bin/env bash
# CPU-only dry run of quality-rows-build.py + quality-rows-merge.sh + the collector's quality
# validation (xtask parity-gate, zero samples). Never takes the GPU lock, never launches CUDA,
# never writes the real ROOT: everything lives in a fresh scratch directory.
#
#   bash quality-rows-dryrun.sh SCRATCH
#
# Placeholder evidence (scratch only):
#   gen/*, task/*        fabricated receipts bound to the final bundle identity (no GPU run exists yet)
#   state/out/case-*     copies of REAL boundary receipts (qualification-core-head-fb5ae9ecbc, bf16/auto,
#                        cases 3,5,7,45,47,49 = fresh/retained_fused x 2047/2048/2049) - older bundle
#   san/<tool>/case-0000 + <tool>.log   REAL vattnfix3-20261030 san-auto-* receipts and logs - older bundle
#   operator/*.json      REAL operator reports from earlier bundles (8 checks)
# Then adversarial mutations, each on its own copy, must be rejected or scored FAIL/INCOMPLETE.
set -euo pipefail
S=${1:?usage: quality-rows-dryrun.sh NEW_SCRATCH_DIR}
mkdir "$S"
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
D=/data/parity4-evidence-20261025
ROOT=$D/final-parity-42800f6278
B=$RT/final-bundle-42800f6278
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BUILD=$HERE/quality-rows-build.py MERGE=$HERE/quality-rows-merge.sh
TOK=/data/ai/models/src/Qwen3.8-27B/tokenizer.json FIX=$RT/inputs/short-eos-fixtures
sha256sum "$ROOT"/{manifest.json,commands.json,quality.json,quality-provenance.json,INPUTS.sha256} > "$S/root-before.sha256"

fabricate() { # EV
    local ev=$1
    mkdir -p "$ev"/{gen,task/ninfer,operator,state/out,san}
    python3 - "$ev" "$ROOT/manifest.json" "$FIX/manifest.json" <<'PY'
import json, os, random, sys
ev, mpath, fpath = sys.argv[1:4]
m = json.load(open(mpath)); ours = m["builds"]["ours"]
cells = {(c["key"]["profile"], c["key"]["input_tokens"]): c["prompt_token_ids"] for c in m["cells"]}
for kv in ("bf16", "fp8"):
    for n in (512, 106):
        for prof in (f"{kv}-off", f"{kv}-mtp4"):
            rnd = random.Random(f"{kv}{n}{prof}")
            ids = [rnd.randrange(1000, 200000) for _ in range(256)]  # placeholder, nondegenerate
            d = f"{ev}/gen/{prof}-{n}"; os.makedirs(d)
            json.dump({"completed": True, "prompt_token_ids": cells[(prof, n)], "generated_token_ids": ids,
                       "build": {"executable_sha256": ours["executable_sha256"], "ptx_sha256": ours["ptx_sha256"]},
                       "placeholder": "FABRICATED dry-run receipt"}, open(f"{d}/measured.json", "w"))
            json.dump({"repetitions": [{"speculation": {"rounds": 97} if "mtp4" in prof else None}],
                       "placeholder": "FABRICATED"}, open(f"{d}/raw.json", "w"))
            open(f"{ev}/gen/{prof}-{n}.rc", "w").write("0\n")
fix = {p["name"]: p["tokens"] for p in json.load(open(fpath))["prompts"]}
names = ["ok", "digit", "planet", "yes"]; answer = {"ok": 3793, "digit": 19, "planet": 42373, "yes": 9175}
json.dump({"prompts": {n: fix[n] for n in names}}, open(f"{ev}/task/fixtures.json", "w"))
for arm in ("control", "candidate"):
    for n in names:
        json.dump({"completed": True, "prompt_token_ids": fix[n], "executable_sha256": ours["executable_sha256"],
                   "repetitions": [{"generated_token_ids": [answer[n], 248046]}], "placeholder": "FABRICATED"},
                  open(f"{ev}/task/ours-{arm}-{n}.json", "w"))
        open(f"{ev}/task/ours-{arm}-{n}.rc", "w").write("0\n")
json.dump({"completed": True, "reference_head": "2c94555b8a74c3feff25df8a50b767c22961e559",
           "repetitions": [{"prompt_token_ids": fix[n], "generated_token_ids": [answer[n], 248046]} for n in names],
           "placeholder": "FABRICATED"}, open(f"{ev}/task/ninfer/adapter-report.json", "w"))
open(f"{ev}/task/ninfer.rc", "w").write("0\n")
PY
    # Real operator reports (earlier bundles) under their check names.
    local -A ops=([prefill-small-kernels-check]=$D/qualification-rest2-head-fb5ae9ecbc/operator__prefill-small-kernels-check.json
        [kv-fp8-prompt-mma-v3-check]=$D/qualification-rest2-head-fb5ae9ecbc/operator__kv-fp8-prompt-mma-v3-check.json
        [verify-attention-mma-check]=$D/vattnfix3-20261030/operator.json
        [fp8-prefill-mainloop-check]=$D/fp8ml-20261030/operator.json
        [fp8-gemm-tail-check]=$D/fp8ml-20261030/tail-operator.json
        [gdn-verify-v2-check]=$D/gdn-20261030/operator.json
        [kv-fp8-verify-v2-check]=$D/fp8vattn-20261030/operator.json
        [mtp-ops-check]=$D/mtpops2-20261030/mtp-ops-check.json)
    : > "$ev/operator/checks.txt"
    for c in "${!ops[@]}"; do cp "${ops[$c]}" "$ev/operator/$c.json"; echo 0 > "$ev/operator/$c.rc"; echo "$c" >> "$ev/operator/checks.txt"; done
    # Real boundary receipts: state = 6 cases, sanitizers = the 2049 fresh depth-4 bf16 auto case.
    jq -n '[["fresh","retained_fused"][] as $path | [2047,2048,2049][] as $n |
        {prompt_tokens:$n,chunk_rows:2048,capacity:40960,output_tokens:16,path:$path,depth:4,
         graph:"auto",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$ev/state/cases.json"
    local i=0 src
    for src in 3 5 7 45 47 49; do
        cp "$(printf '%s/qualification-core-head-fb5ae9ecbc/boundary-bf16-auto/case-%04d.json' "$D" "$src")" \
           "$(printf '%s/state/out/case-%04d.json' "$ev" "$i")"; i=$((i + 1))
    done
    echo '{"all_passed":true,"cases":6}' > "$ev/state/out/summary.json"; echo 0 > "$ev/state/run.rc"
    for tool in memcheck synccheck racecheck; do
        mkdir "$ev/san/$tool"
        cp "$D/vattnfix3-20261030/san-auto-$tool/case-0000.json" "$D/vattnfix3-20261030/san-auto-$tool/summary.json" "$ev/san/$tool/"
        cp "$D/vattnfix3-20261030/san-auto-$tool.log" "$ev/san/$tool.log"; echo 0 > "$ev/san/$tool.rc"
    done
    # The real producer writes inputs.sha256 and copies itself + the builder (merge records them).
    cp "$HERE/quality-rows-run.sh" "$BUILD" "$ev/"
    echo "PLACEHOLDER dry-run evidence; no GPU inputs" > "$ev/inputs.sha256"
}

root_copy() { mkdir "$1"; cp "$ROOT"/{manifest.json,commands.json,quality.json,quality-provenance.json,INPUTS.sha256} "$1/"; }
gate_quality() { # ROOT OUTJSON -> prints quality failures/incomplete
    printf '[]\n' > "$S/samples.json"
    CUDA_VISIBLE_DEVICES='' "$B/xtask" specialize parity-gate --manifest "$1/manifest.json" \
        --samples "$S/samples.json" --quality "$1/quality.json" --output "$2" > "$2.log" 2>&1 || true
    jq -r '"verdict=\(.verdict) quality_failures=\([.failures[]|select(test("quality|task";"i"))]) quality_incomplete=\([.incomplete[]|select(test("quality";"i"))])"' "$2"
}

echo "== 0. baseline: real ROOT quality.json through the gate (expect 8 missing quality rows)"
root_copy "$S/root-baseline"; gate_quality "$S/root-baseline" "$S/gate-baseline.json"
echo "== 1. build rows from placeholder evidence"
fabricate "$S/ev"
python3 "$BUILD" "$S/ev" "$ROOT/manifest.json" "$B" "$TOK" | tee "$S/build.out"
echo "== 2. merge into scratch ROOT copy + gate"
root_copy "$S/root"
bash "$MERGE" "$S/root" "$S/ev" "$B/xtask" | tee "$S/merge.out"
gate_quality "$S/root" "$S/gate-merged.json"
jq -r '.incomplete[]' "$S/gate-merged.json" | sed -E 's/ for .*| \{.*|\(.*//; s/pair [0-9]+/pair N/' | sort | uniq -c

echo "== 3. adversarial cases"
adv() { # NAME MUTATION(ev dir) EXPECT(regex on outcome)
    local name=$1 mut=$2 expect=$3 ev=$S/adv-$1 out
    cp -a "$S/ev" "$ev"; rm -rf "$ev/rows" "$ev/quality-rows.json"
    eval "$mut"
    out=$(python3 "$BUILD" "$ev" "$ROOT/manifest.json" "$B" "$TOK" 2>&1) || true
    if [[ -f $ev/quality-rows.json ]]; then
        root_copy "$S/root-adv-$name"
        local m; m=$(bash "$MERGE" "$S/root-adv-$name" "$ev" "$B/xtask" 2>&1) || true
        out="$out"$'\n'"$m"
    fi
    printf '%s\n' "$out" > "$S/adv-$name.out"
    if grep -Eq "$expect" <<<"$out"; then echo "ADV_PASS $name (matched: $expect)"; else echo "ADV_FAIL $name"; tail -5 <<<"$out"; fi
}
adv loop8 'python3 -c "import json;p=\"$ev/gen/bf16-mtp4-512/measured.json\";d=json.load(open(p));d[\"generated_token_ids\"]=d[\"generated_token_ids\"][:200]+list(range(500,508))*7;json.dump(d,open(p,\"w\"))"' 'quality threshold failed.*Generation.*bf16'
adv runaway 'python3 -c "import json;p=\"$ev/gen/fp8-mtp4-106/measured.json\";d=json.load(open(p));d[\"generated_token_ids\"]=d[\"generated_token_ids\"][:248]+[248046]*8;json.dump(d,open(p,\"w\"))"' 'quality threshold failed.*Generation.*fp8'
adv short-gen 'python3 -c "import json;p=\"$ev/gen/bf16-mtp4-512/measured.json\";d=json.load(open(p));d[\"generated_token_ids\"]=d[\"generated_token_ids\"][:255];json.dump(d,open(p,\"w\"))"' 'Generation.*bf16'
adv wrong-bundle 'python3 -c "import json;p=\"$ev/gen/fp8-off-512/measured.json\";d=json.load(open(p));d[\"build\"][\"ptx_sha256\"]=\"0\"*64;json.dump(d,open(p,\"w\"))"' 'failed/zero-dispatch quality row.*Generation.*fp8'
adv missing-gen 'rm -rf "$ev/gen/bf16-off-106"' 'unfinished row quality-generation-bf16'
adv task-wrong 'python3 -c "import json;p=\"$ev/task/ours-candidate-digit.json\";d=json.load(open(p));d[\"repetitions\"][0][\"generated_token_ids\"]=[20];json.dump(d,open(p,\"w\"))"' 'quality threshold failed.*Task|task accuracy regresses'
adv op-bound 'jq ".all_passed=false" "$ev/operator/mtp-ops-check.json" > "$ev/t" && mv "$ev/t" "$ev/operator/mtp-ops-check.json"' 'quality threshold failed.*Operator'
adv op-guard 'jq ".correctness[0].mma.guards_intact=false" "$ev/operator/verify-attention-mma-check.json" > "$ev/t" && mv "$ev/t" "$ev/operator/verify-attention-mma-check.json"' 'quality threshold failed.*Operator'
adv state-hash 'jq ".skip.boundaries[0].target.regions[0].data.sha256=\"0\"" "$ev/state/out/case-0002.json" > "$ev/t" && mv "$ev/t" "$ev/state/out/case-0002.json"' 'quality threshold failed.*State'
adv state-missing 'jq ".run.boundaries|=.[0:1]" "$ev/state/out/case-0005.json" > "$ev/t" && mv "$ev/t" "$ev/state/out/case-0005.json"' 'quality threshold failed.*State|missing completion/boundaries.*State'
adv identity-waiver 'jq ".all_passed=false|.error=\"ordinary/speculative continuation mismatch\"" "$ev/state/out/case-0000.json" > "$ev/t" && mv "$ev/t" "$ev/state/out/case-0000.json"; echo 1 > "$ev/state/run.rc"' 'QUALITY_GATE_COMPLETE'
adv other-harness-error 'jq ".all_passed=false|.error=\"target frontier mismatch\"" "$ev/san/memcheck/case-0000.json" > "$ev/t" && mv "$ev/t" "$ev/san/memcheck/case-0000.json"; echo 1 > "$ev/san/memcheck.rc"' 'Memcheck'
adv race-hazard 'sed -i "s/RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)/RACECHECK SUMMARY: 2 hazards displayed (2 errors, 0 warnings)/" "$ev/san/racecheck.log"' 'quality threshold failed.*Racecheck'
adv no-summary 'sed -i "/ERROR SUMMARY/d" "$ev/san/synccheck.log"' 'missing completion/boundaries.*Synccheck'
adv sanitizer-exit 'echo 3 > "$ev/san/memcheck.rc"' 'failed/zero-dispatch quality row.*Memcheck'
# Merge-level refusals (on the good rows).
echo "-- merge refusals"
root_copy "$S/root-twice"; bash "$MERGE" "$S/root-twice" "$S/ev" > /dev/null
bash "$MERGE" "$S/root-twice" "$S/ev" > "$S/merge-twice.out" 2>&1 && echo "ADV_FAIL merge-twice" || echo "ADV_PASS merge-twice ($(tail -1 "$S/merge-twice.out"))"
root_copy "$S/root-ran"; : > "$S/root-ran/parity.json"
bash "$MERGE" "$S/root-ran" "$S/ev" > "$S/merge-ran.out" 2>&1 && echo "ADV_FAIL merge-after-run" || echo "ADV_PASS merge-after-run ($(tail -1 "$S/merge-ran.out"))"
cp -a "$S/ev" "$S/ev-tamper"; jq '.tampered=true' "$S/ev-tamper/rows/quality-operator-bf16-default-unbound-operator.json" > "$S/t" && mv "$S/t" "$S/ev-tamper/rows/quality-operator-bf16-default-unbound-operator.json"
root_copy "$S/root-tamper"
bash "$MERGE" "$S/root-tamper" "$S/ev-tamper" > "$S/merge-tamper.out" 2>&1 && echo "ADV_FAIL merge-tampered-evidence" || echo "ADV_PASS merge-tampered-evidence ($(grep -o 'row evidence changed[^"]*' "$S/merge-tamper.out" | head -1))"
cp -a "$S/ev" "$S/ev-partial"; rm -rf "$S/ev-partial/rows" "$S/ev-partial/quality-rows.json"; rm "$S/ev-partial/san/racecheck.log"
python3 "$BUILD" "$S/ev-partial" "$ROOT/manifest.json" "$B" "$TOK" > /dev/null
root_copy "$S/root-partial"
bash "$MERGE" "$S/root-partial" "$S/ev-partial" > "$S/merge-partial.out" 2>&1 && echo "ADV_FAIL merge-unfinished-row" || echo "ADV_PASS merge-unfinished-row ($(grep -o 'unfinished row [^:]*' "$S/merge-partial.out" | head -1))"
echo "== 4. real ROOT untouched"
sha256sum -c --quiet "$S/root-before.sha256" && [[ ! -e $ROOT/quality.json.pre-qrows ]] && echo "ROOT_UNCHANGED"
echo "QROWS_DRYRUN_END scratch=$S"
