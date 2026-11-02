#!/usr/bin/env bash
# CPU-only prechecks for the final parity ROOT. Never takes /tmp/mesh-specialize-gpu0.lock, never launches CUDA.
#   bash final-parity-precheck.sh ROOT RUN_PARITY_SH
# 1. Runs run-parity.sh's own preflight verbatim (every line before `exec 9>` = the GPU lock), with its
#    EXIT trap replaced so no ROOT/parity.json is written (a written one would block the real run).
# 2. Structural plan check (parity-plan.sh check) and the adapter receipt binding of ninfer_bench.rs::verify_adapter.
# 3. xtask parity-gate with zero samples: manifest validation + quality.json admission (expect INCOMPLETE, 0 failures).
# 4. Admission dry-run: real `parity-run` admit() over a copy of all 490 jobs with /usr/bin/true as executable.
set -uo pipefail
ROOT=$1; RUNP=$2
[[ -n ${OURS_XTASK:-} && -n ${NINFER_XTASK:-} && -n ${PTX:-} ]] || { echo "export the run env first" >&2; exit 2; }
W=$(mktemp -d "${TMPDIR:-/tmp}/final-precheck.XXXXXX")
status=0

echo "== 1. run-parity.sh preflight (up to, not including, the GPU lock)"
awk '/^exec 9>\/tmp\/mesh-specialize-gpu0.lock/ {exit}
     /^trap finish EXIT$/ {print "trap '\''rc=$?; [[ $rc == 0 ]] && echo RUN_PARITY_PREFLIGHT_PASS || echo \"RUN_PARITY_PREFLIGHT_FAIL: $error\"'\'' EXIT"; next}
     {print}' "$RUNP" > "$W/preflight.sh"
grep -q 'flock\|gpu0.lock' "$W/preflight.sh" && { echo "preflight extract contains the GPU lock" >&2; exit 3; }
bash "$W/preflight.sh" "$ROOT" || status=1
[[ ! -e $ROOT/parity.json && ! -e $ROOT/parity-run ]] || { echo "preflight left output in ROOT" >&2; status=1; }

echo "== 2a. commands.json structure"
bash "$(dirname "$0")/final-parity-plan.sh" check "$ROOT" || status=1
echo "== 2b. adapter receipt binding (ninfer_bench.rs::verify_adapter)"
A=$(jq -r '.jobs[]|select(.side=="ninfer")|.args[(.args|index("--adapter"))+1]' "$ROOT/commands.json" | sort -u)
[[ $(wc -l <<<"$A") == 1 ]] || { echo "adapter path not unique"; status=1; }
R=$(dirname "$A")/SHA256SUMS
if [[ $(sha256sum "$R" | cut -d' ' -f1) == $(jq -r .builds.ninfer.build_receipt_sha256 "$ROOT/manifest.json") \
   && $(awk '$2=="ninfer_parity_adapter"{print $1}' "$R") == $(sha256sum "$A" | cut -d' ' -f1) \
   && $(awk '$2=="ninfer_parity_adapter"' "$R" | wc -l) == 1 ]]; then echo "ADAPTER_RECEIPT_OK $A"; else echo "ADAPTER_RECEIPT_FAIL"; status=1; fi
echo "== 2c. every job path exists"
jq -r '.jobs[]|.executable, (.args as $a|["--artifact","--ptx","--adapter"][] as $f|($a|index($f)) as $i|select($i)|$a[$i+1])' "$ROOT/commands.json" \
  | sort -u | while read -r p; do [[ -e $p ]] && echo "exists $p" || { echo "MISSING $p"; exit 1; }; done || status=1

echo "== 3. parity-gate (CPU): manifest + quality admission"
printf '[]\n' > "$W/samples.json"
CUDA_VISIBLE_DEVICES= "$OURS_XTASK" specialize parity-gate --manifest "$ROOT/manifest.json" --samples "$W/samples.json" \
    --quality "$ROOT/quality.json" --output "$W/gate.json" > "$W/gate.log" 2>&1; echo "parity-gate rc=$? (nonzero expected: no samples)"
if jq -e '.failures==[] and .verdict=="INCOMPLETE"' "$W/gate.json" >/dev/null; then
  jq -r '"GATE verdict=\(.verdict) failures=\(.failures|length) incomplete=\(.incomplete|length)"' "$W/gate.json"
  jq -r '.incomplete[]' "$W/gate.json" | sed -E 's/ for .*| \{.*|\(.*//; s/pair [0-9]+/pair N/' | sort | uniq -c
  jq -r '.incomplete[]|select(test("quality"))' "$W/gate.json"
else echo "GATE_FAIL"; cat "$W/gate.log"; jq . "$W/gate.json"; status=1; fi

echo "== 4. admission dry-run (490 jobs, stub executable, real admit())"
stub=$(readlink -f /usr/bin/true); sh=$(sha256sum "$stub" | cut -d' ' -f1)
mkdir "$W/root"
jq --arg h "$sh" '.builds.ours.executable_sha256=$h | .builds.ninfer.executable_sha256=$h' "$ROOT/manifest.json" > "$W/root/manifest.json"
jq --arg s "$stub" --arg from "$ROOT/" --arg to "$W/root/" \
   '.jobs |= map(.executable=$s | .receipt_directory |= sub("^"+$from; $to) | .args |= map(sub("^"+$from; $to)))' \
   "$ROOT/commands.json" > "$W/root/commands.json"
cp "$ROOT/quality.json" "$W/root/quality.json"
CUDA_VISIBLE_DEVICES= "$OURS_XTASK" specialize parity-run --manifest "$W/root/manifest.json" --commands "$W/root/commands.json" \
    --quality "$W/root/quality.json" --output "$W/root/parity-run" > "$W/dry.log" 2>&1; echo "parity-run rc=$? (nonzero expected: stub writes no receipts)"
if jq -e '(.attempts|length)==1 and .attempts[0].job_index==0 and .attempts[0].success==true' "$W/root/parity-run/runner-status.json" >/dev/null; then
  echo "ADMISSION_DRY_RUN_OK jobs=$(jq '.jobs|length' "$W/root/commands.json") stopped_at: $(jq -r .error "$W/root/parity-run/runner-status.json")"
else echo "ADMISSION_DRY_RUN_FAIL"; cat "$W/dry.log"; jq . "$W/root/parity-run/runner-status.json"; status=1; fi

echo "scratch: $W"
[[ $status == 0 ]] && echo "FINAL_PRECHECK_PASS" || echo "FINAL_PRECHECK_FAIL"
exit $status
