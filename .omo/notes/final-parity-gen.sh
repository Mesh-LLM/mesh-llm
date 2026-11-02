#!/usr/bin/env bash
# Generate the final 35-cell parity ROOT (manifest.json, commands.json, quality.json, quality-provenance.json)
# for one ours bundle + one NInfer adapter build. CPU only; never takes the GPU lock. Run on Carrack.
#
#   bash final-parity-gen.sh            -> creates $ROOT (must not exist)
#
# Inputs (env overrides allowed): REV, RT, BUNDLE, ADAPTER_DIR, TREE, ROOT, BASE_MANIFEST, PLAN.
set -euo pipefail
REV=${REV:-42800f62786b2b915dad2aac1e62afd3f611b398}; SHORT=${REV:0:10}
RT=${RT:-/home/ndizazzo/dev/mesh/worktrees/parity4-20261025}
D=/data/parity4-evidence-20261025
BUNDLE=${BUNDLE:-$RT/final-bundle-$SHORT}
ADAPTER_DIR=${ADAPTER_DIR:-$RT/final-ninfer-adapter}
TREE=${TREE:-$RT/final-tree-$SHORT/tree}
ROOT=${ROOT:-$D/final-parity-$SHORT}
KN=$TREE/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025
BASE_MANIFEST=${BASE_MANIFEST:-$KN/parity-manifest-default-quality.json}
PLAN=${PLAN:-$RT/inputs/final-parity-plan.sh}
NINFER_SRC=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
PIN=2c94555b8a74c3feff25df8a50b767c22961e559
STAGE=$RT/tmp/final-parity-$SHORT-stage
JOBS=$RT/tmp/final-parity-$SHORT-jobs

[[ ! -e $ROOT ]] || { echo "ROOT exists: $ROOT" >&2; exit 2; }
(cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS)
(cd "$ADAPTER_DIR" && sha256sum -c --quiet SHA256SUMS)
[[ $(cat "$BUNDLE/SOURCE_REVISION") == "$REV" ]]
[[ $(git -C "$NINFER_SRC" rev-parse HEAD) == "$PIN" && -z $(git -C "$NINFER_SRC" status --porcelain) ]]
h() { sha256sum "$1" | cut -d' ' -f1; }

# Ours source tree hash: convention of run-current-integrated-regression.sh / parity-manifest.md
# (sha256 of the sorted, null-delimited sha256sum listing of .rs under engine src/reference + xtask src).
OURS_TREE=$(cd "$TREE" && find crates/mesh-specialize/src crates/mesh-specialize/reference tools/xtask/src \
    -type f -name '*.rs' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
NINFER_TREE=$(git -C "$NINFER_SRC" archive HEAD | sha256sum | cut -d' ' -f1)
NINFER_LIB_SHA=$(h "$NINFER_SRC/build/rtx5090-dev/src/runtime/libninfer_engine.a")
XTASK_SHA=$(h "$BUNDLE/xtask")

rm -rf "$STAGE"; mkdir -p "$STAGE"
# Builds: everything except the identities below is inherited verbatim from the committed manifest
# (cells, prompts, required_quality, statistical contract, speculative_identity=quality).
jq --arg rev "$REV" --arg tree "$OURS_TREE" --arg orcpt "$(h "$BUNDLE/SHA256SUMS")" \
   --arg xt "$XTASK_SHA" --arg ptx "$(h "$BUNDLE/probes.ptx")" \
   --arg ntree "$NINFER_TREE" --arg nrcpt "$(h "$ADAPTER_DIR/SHA256SUMS")" --arg nlib "$NINFER_LIB_SHA" '
  .builds.ours += {source_revision:$rev, source_tree_sha256:$tree, build_receipt_sha256:$orcpt,
                   executable_sha256:$xt, ptx_sha256:$ptx}
  | .builds.ninfer += {source_tree_sha256:$ntree, build_receipt_sha256:$nrcpt,
                       executable_sha256:$xt, ptx_sha256:$nlib}' "$BASE_MANIFEST" > "$STAGE/manifest.json"

mkdir "$ROOT"
OURS_XTASK=$BUNDLE/xtask NINFER_XTASK=$BUNDLE/xtask PTX=$BUNDLE/probes.ptx \
ADAPTER=$ADAPTER_DIR/ninfer_parity_adapter JOB_TMP=$JOBS MANIFEST_SRC=$STAGE/manifest.json \
    bash "$PLAN" gen "$ROOT"

python3 - "$ROOT" "$D" "$OURS_TREE" "$KN" <<'PY'
import hashlib, json, sys
root, D, tree, kn = sys.argv[1:5]
manifest = json.load(open(f"{root}/manifest.json"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
# NLL evidence for the default stack at HEAD. Only two promoted defaults since the last quality
# runs are CHANGED arithmetic: verify attention grouped MMA (88e269f4eb, BF16 KV only) and MTP draft
# FC tiled Q8 MMA (2094d80696). All other promoted defaults are EXACT (bit-identical operators,
# identical IDs) and cannot move NLL.
#  - BF16 rows: vattn-nll-20261030 = the 88e269f4eb candidate scored against the exact control.
#  - FP8 rows: verify attention MMA never selects FP8 KV (17d4fcc102 auto), so the FP8 default NLL
#    is the pre-existing default run (512/4096) and the FP8 8192 candidate run (b74cca4642).
#  - MTP FC MMA: NLL scoring runs the target only; mtpfc-nll-20261030 (512) recorded in provenance.
src = {}
for ctx in (512, 4096, 8192):
    b = f"{D}/vattn-nll-20261030/bf16-{ctx}"
    src[("bf16", ctx, "verify")] = (f"{b}-compare-verify.json", f"{b}-on", f"{b}-repeat")
    src[("bf16", ctx, "decode")] = (f"{b}-compare-decode.json", f"{b}-on-decode", f"{b}-repeat-decode")
for ctx in (512, 4096):
    b = f"{D}/quality-fp8-default-20261029/quality__fp8__{ctx}__"
    src[("fp8", ctx, "verify")] = (f"{b}compare.json", f"{b}on", f"{b}repeat")
    src[("fp8", ctx, "decode")] = (f"{b}compare-decode.json", f"{b}on-decode", f"{b}repeat-decode")
b = f"{D}/quality-fp8-8192-candidate-20261029/fp8-8192-"
src[("fp8", 8192, "verify")] = (f"{b}compare-verify.json", f"{b}on", f"{b}repeat")
src[("fp8", 8192, "decode")] = (f"{b}compare-decode.json", f"{b}on-decode", f"{b}repeat-decode")

rows, prov = [], {"schema": "final-parity-quality-provenance-v1", "source_sha256_join": tree,
                  "sources": {}, "unproduced_required_keys": []}
for key in manifest["required_quality"]:
    if key["kind"] != "nll":
        prov["unproduced_required_keys"].append(key); continue
    kv, ctx, mode, dom = key["kv"], key["context"], key["mode"], key["domain"]
    cmp_path, on, rep = src[(kv, ctx, mode)]
    cmp = json.load(open(cmp_path))
    onm, repm = json.load(open(f"{on}/manifest.json")), json.load(open(f"{rep}/manifest.json"))
    assert cmp["verdict"] == "PASS" and cmp["score_record_repeatable"] is True, cmp_path
    assert cmp["score_mode"] == mode == onm["score_mode"] == repm["score_mode"], cmp_path
    assert onm["context_tokens"] == ctx and onm["stride_tokens"] == key["stride"], on
    assert onm["artifact_sha256"] == manifest["builds"]["ours"]["model_sha256"], on
    on_h = {s["id"]: s["full_logits_sha256"] for s in onm["streams"]}
    rep_h = {s["id"]: s["full_logits_sha256"] for s in repm["streams"]}
    ninfer = cmp["ninfer"]["candidate"]
    if dom == "overall":
        part, ref = cmp["overall"], ninfer["overall"]["ninfer_mean_nll"]
        cat = lambda m: hashlib.sha256("".join(m[i] + "\n" for i in sorted(m)).encode()).hexdigest()
        lg, rlg = cat(on_h), cat(rep_h)
    else:
        part = cmp["domains"][dom]
        (stream,) = [s for s in ninfer["streams"] if s["domain"] == dom]
        ref = stream["ninfer_mean_nll"]
        lg, rlg = on_h[stream["id"]], rep_h[stream["id"]]
    dispatch = onm["stream_forward"]["head_schedule"]["selected_mma"]
    assert dispatch > 0
    rid = f"quality-nll-{kv}-{ctx}-{mode}-{dom}"
    rows.append({"schema": "ninfer-parity-v2", "key": key, "receipt_id": rid, "source_sha256": tree,
                 "raw_output_sha256": sha(cmp_path), "exit_code": 0, "completed": True,
                 "dispatch_count": dispatch,
                 "evidence": {"kind": "nll", "control": part["control_mean_nll"],
                              "candidate": part["candidate_mean_nll"], "reference": ref,
                              "tail_loss_fraction": part["tail_loss_fraction"], "overall": dom == "overall",
                              "logits_sha256": lg, "repeated_logits_sha256": rlg,
                              "targets": part["scored_tokens"]}})
    prov["sources"][rid] = {"compare": cmp_path, "compare_sha256": sha(cmp_path),
                            "candidate_manifest_sha256": sha(f"{on}/manifest.json"),
                            "repeat_manifest_sha256": sha(f"{rep}/manifest.json"),
                            "candidate_ptx_sha256": onm["ptx_sha256"]}
m = f"{D}/mtpfc-nll-20261030"
prov["mtp_fc_mma_2094d80696"] = {
    "note": "NLL scoring runs the target only; the MTP draft FC cannot change these rows. 512 evidence:",
    **{k: {"path": f"{m}/bf16-512-compare-{k}.json", "sha256": sha(f"{m}/bf16-512-compare-{k}.json"),
           "nll_relative_increase": json.load(open(f"{m}/bf16-512-compare-{k}.json"))["overall"]["nll_relative_increase"],
           "candidate_mean_nll": json.load(open(f"{m}/bf16-512-compare-{k}.json"))["overall"]["candidate_mean_nll"]}
       for k in ("verify", "decode")}}
prov["mtp_attention_mma_8d3d1682b3"] = {"note": "CHANGED arithmetic is draft-only; NLL scoring runs only the target. Promotions since 42800f6278 otherwise EXACT: 40c494c4bb five-row, a8f0018ee2 device proposal, a774762e87 PDL verify, 577b99011e prefill vector IO."}
prov["verify_attention_mma_88e269f4eb"] = {"evidence": f"{D}/vattn-nll-20261030",
    "promotion_note": f"{kn}/verify-attention-mma-promotion-20261030.md"}
json.dump(rows, open(f"{root}/quality.json", "w"), indent=1)
json.dump(prov, open(f"{root}/quality-provenance.json", "w"), indent=1)
print(f"QUALITY_ROWS {len(rows)} unproduced {len(prov['unproduced_required_keys'])}")
PY
(cd "$ROOT" && sha256sum manifest.json commands.json quality.json quality-provenance.json > INPUTS.sha256)
printf 'FINAL_PARITY_GEN_OK root=%s ours_tree=%s xtask=%s\n' "$ROOT" "$OURS_TREE" "$XTASK_SHA"
