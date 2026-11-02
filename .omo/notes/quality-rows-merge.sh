#!/usr/bin/env bash
# Merge the 8 produced non-NLL rows into a parity ROOT's quality.json and regenerate
# quality-provenance.json and INPUTS.sha256. CPU only; never takes the GPU lock.
#
#   bash quality-rows-merge.sh ROOT EVIDENCE_ROOT [XTASK]
#
# Refuses if ROOT already has parity.json or parity-run/ (frozen inputs are archived by the run),
# if the rows do not exactly cover the manifest's unproduced keys, or if a row is not completed.
# Keeps ROOT/quality.json.pre-qrows and quality-provenance.json.pre-qrows. With XTASK it then
# runs the CPU parity-gate (zero samples) and requires 0 quality failures and 0 missing rows.
set -euo pipefail
ROOT=$(cd "${1:?usage: quality-rows-merge.sh ROOT EVIDENCE_ROOT [XTASK]}" && pwd -P)
EV=$(cd "${2:?EVIDENCE_ROOT}" && pwd -P)
XTASK=${3:-}
[[ ! -e $ROOT/parity.json && ! -e $ROOT/parity-run ]] || { echo "ROOT already ran; use a new ROOT" >&2; exit 2; }
[[ ! -e $ROOT/quality.json.pre-qrows ]] || { echo "rows already merged into $ROOT" >&2; exit 2; }
(cd "$ROOT" && sha256sum -c --quiet INPUTS.sha256)
python3 - "$ROOT" "$EV" <<'PY'
import hashlib, json, os, sys
root, ev = sys.argv[1:3]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
manifest = json.load(open(f"{root}/manifest.json"))
quality = json.load(open(f"{root}/quality.json"))
prov = json.load(open(f"{root}/quality-provenance.json"))
new = json.load(open(f"{ev}/quality-rows.json"))
canon = lambda k: json.dumps(k, sort_keys=True)
missing = {canon(k) for k in prov["unproduced_required_keys"]}
assert missing == {canon(r["key"]) for r in new} and len(new) == len(missing) == 8, "rows != unproduced keys"
assert not ({canon(r["key"]) for r in quality} & missing), "a key is already present"
required = {canon(k) for k in manifest["required_quality"]}
tree = manifest["builds"]["ours"]["source_tree_sha256"]
for r in new:
    assert canon(r["key"]) in required and r["source_sha256"] == tree, r["receipt_id"]
    assert r["completed"] is True and r["exit_code"] is not None and r["raw_output_sha256"], \
        f"unfinished row {r['receipt_id']}: rerun the scenario, do not merge"
    evidence_file = f"{ev}/rows/{r['receipt_id']}.json"
    assert sha(evidence_file) == r["raw_output_sha256"], f"row evidence changed: {evidence_file}"
for name in ("quality.json", "quality-provenance.json"):
    os.rename(f"{root}/{name}", f"{root}/{name}.pre-qrows")
json.dump(quality + new, open(f"{root}/quality.json", "x"), indent=1)
prov["unproduced_required_keys"] = []
prov["produced_rows_20261030"] = {
    "evidence_root": ev, "producer": f"{ev}/quality-rows-run.sh", "builder": f"{ev}/quality-rows-build.py",
    "inputs_sha256": sha(f"{ev}/inputs.sha256"), "quality_rows_sha256": sha(f"{ev}/quality-rows.json"),
    "binding_note": ".omo/notes/quality-rows.md",
    "rows": {r["receipt_id"]: {"evidence": f"{ev}/rows/{r['receipt_id']}.json",
                               "evidence_sha256": r["raw_output_sha256"],
                               "case": r["key"]["case"], "kind": r["key"]["kind"], "kv": r["key"]["kv"]}
             for r in new}}
json.dump(prov, open(f"{root}/quality-provenance.json", "x"), indent=1)
print(f"MERGED rows={len(quality) + len(new)} (nll={len(quality)}, produced={len(new)})")
PY
(cd "$ROOT" && sha256sum manifest.json commands.json quality.json quality-provenance.json > INPUTS.sha256)
cat "$ROOT/INPUTS.sha256"
if [[ -n $XTASK ]]; then
    W=$(mktemp -d "${TMPDIR:-/tmp}/qrows-gate.XXXXXX")
    printf '[]\n' > "$W/samples.json"
    CUDA_VISIBLE_DEVICES='' "$XTASK" specialize parity-gate --manifest "$ROOT/manifest.json" \
        --samples "$W/samples.json" --quality "$ROOT/quality.json" --output "$W/gate.json" > "$W/gate.log" 2>&1 || true
    jq -r '"GATE verdict=\(.verdict) failures=\(.failures|length) incomplete=\(.incomplete|length) quality_failures=\([.failures[]|select(test("quality|task";"i"))]|length) quality_incomplete=\([.incomplete[]|select(test("quality";"i"))]|length)"' "$W/gate.json"
    jq -r '.failures[], (.incomplete[]|select(test("quality";"i")))' "$W/gate.json"
    jq -e '([.failures[]|select(test("quality|task";"i"))]|length)==0 and ([.incomplete[]|select(test("quality";"i"))]|length)==0' \
        "$W/gate.json" >/dev/null && echo "QUALITY_GATE_COMPLETE gate=$W/gate.json" || { echo "QUALITY_GATE_NOT_COMPLETE gate=$W/gate.json"; exit 1; }
fi
