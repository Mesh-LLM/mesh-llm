#!/usr/bin/env bash
# CPU-only preparation. No xtask invocation, GPU lock, service action, or build.
# Usage: bash fresh-parity-preflight.sh ABS_EXISTING_EMPTY_ROOT
# Local quality-only fixtures: bash fresh-parity-preflight.sh --check-quality-fixtures
set -euo pipefail
fail() { printf 'fresh parity preparation: %s\n' "$*" >&2; exit 2; }
check_quality() {
    if [[ $1 == 1 ]]; then
        jq -e -s 'length==1 and .[0]==[]' "$2" >/dev/null || {
            printf 'collection-only requires exactly one empty JSON array; partial quality is rejected\n' >&2
            return 2
        }
    else
        jq -e -s --slurpfile manifest "$3" '
            length==1 and (.[0] | type=="array" and length>0 and
                all(.[]; .schema=="ninfer-parity-v2" and .completed==true and .exit_code==0 and
                    .source_sha256==$manifest[0].builds.ours.source_tree_sha256))
            ' "$2" >/dev/null || {
                printf 'quality input is absent, incomplete, or not joined to this source tree\n' >&2
                return 2
            }
    fi
}
archive_quality() {
    cp "$2" "$3/quality.json"
    cmp "$2" "$3/quality.json" || return 2
    if [[ $1 == 1 ]]; then
        jq -n --arg sha "$(sha256sum "$3/quality.json" | cut -d' ' -f1)" '
            {schema:"fresh-parity-preparation-v1",collection_only:true,quality_status:"pending",
             quality_sha256:$sha,c2_complete:false,speculative_token_identity_certified:false}
            ' > "$3/quality-pending.json"
    fi
}
if [[ ${1:-} == --check-quality-fixtures ]]; then
    [[ $# == 1 ]] || fail 'fixture mode takes no additional arguments'
    fixture=$(mktemp -d)
    trap 'rm -r "$fixture"' EXIT
    printf '[]\n' > "$fixture/empty.json"
    printf '[{}]\n' > "$fixture/partial.json"
    printf '{}\n' > "$fixture/object.json"
    printf '[]\n[]\n' > "$fixture/multiple.json"
    printf '{"builds":{"ours":{"source_tree_sha256":"fixture-only"}}}\n' > "$fixture/manifest.json"
    if check_quality 0 "$fixture/empty.json" "$fixture/manifest.json"; then fail 'default admitted []'; fi
    printf 'PASS default rejects []\n'
    check_quality 1 "$fixture/empty.json" "$fixture/manifest.json"
    archive_quality 1 "$fixture/empty.json" "$fixture"
    cmp "$fixture/empty.json" "$fixture/quality.json"
    jq -e --arg sha "$(sha256sum "$fixture/empty.json" | cut -d' ' -f1)" '
        .collection_only==true and .quality_status=="pending" and .quality_sha256==$sha and
        .c2_complete==false and .speculative_token_identity_certified==false
        ' "$fixture/quality-pending.json" >/dev/null
    printf 'PASS explicit mode accepts [] and archives exact bytes with pending receipt\n'
    for rejected in partial object multiple; do
        if check_quality 1 "$fixture/$rejected.json" "$fixture/manifest.json"; then fail "collection admitted $rejected"; fi
        printf 'PASS explicit mode rejects %s\n' "$rejected"
    done
    exit 0
fi
[[ $# == 1 && $1 == /* && -d $1 && ! -L $1 ]] || fail 'supply one absolute, existing empty evidence directory'
ROOT=$(cd "$1" && pwd -P)
COLLECTION_ONLY=${PARITY_COLLECTION_ONLY:-0}
[[ $COLLECTION_ONLY == 0 || $COLLECTION_ONLY == 1 ]] || fail 'PARITY_COLLECTION_ONLY must be 0 or 1'
SPECULATIVE_IDENTITY=${SPECULATIVE_IDENTITY-quality}
[[ $SPECULATIVE_IDENTITY == exact || $SPECULATIVE_IDENTITY == quality ]] || fail 'SPECULATIVE_IDENTITY must be exact or quality'
readonly LEGACY_REV=d7129544895bf001b2882e4f929a379fc3e58433
CURRENT_INPUTS=0
if [[ ${CURRENT_POLICY_ATTESTATION+x} || ${CURRENT_POLICY_ATTESTATION_SHA256+x} ]]; then
    [[ -n ${CURRENT_POLICY_ATTESTATION:-} && ${CURRENT_POLICY_ATTESTATION_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || fail 'current attestation path and SHA256 must be supplied together'
    CURRENT_INPUTS=1
fi
readonly PIN=2c94555b8a74c3feff25df8a50b767c22961e559
for tool in jq sha256sum git find sort xargs cut cmp bash realpath; do
    command -v "$tool" >/dev/null || fail "missing command: $tool"
done
for key in BUNDLE TREE ADAPTER_DIR NINFER_SOURCE_ROOT NINFER_ENGINE_LIB \
    MANIFEST_SRC QUALITY_SRC PLAN RUN_PARITY ARTIFACT JOB_TMP NINFER_LIB; do
    [[ -n ${!key:-} ]] || fail "missing required input: $key (see runbook)"
done
for key in BUNDLE TREE ADAPTER_DIR NINFER_SOURCE_ROOT; do
    [[ ${!key} == /* && -d ${!key} ]] || fail "invalid absolute directory: $key"
done
NINFER_XTASK=${NINFER_XTASK-$BUNDLE/xtask}
[[ $NINFER_XTASK == /* && -f $NINFER_XTASK && -x $NINFER_XTASK && ! -L $NINFER_XTASK ]] || fail 'NINFER_XTASK must be an absolute executable file'
[[ $(realpath -- "$NINFER_XTASK") == "$NINFER_XTASK" ]] || fail 'NINFER_XTASK must be canonical'
for key in NINFER_ENGINE_LIB MANIFEST_SRC QUALITY_SRC PLAN RUN_PARITY ARTIFACT; do
    [[ ${!key} == /* && -s ${!key} && -f ${!key} ]] || fail "missing absolute nonempty file: $key"
done
[[ $JOB_TMP == /* && ! -e $JOB_TMP && ! -L $JOB_TMP ]] || fail 'JOB_TMP must be an absolute unused path'
[[ $JOB_TMP != "$ROOT" && $JOB_TMP != "$ROOT/"* && $ROOT != "$JOB_TMP/"* ]] || fail 'JOB_TMP and ROOT must not overlap'
[[ -z $(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit) ]] || fail 'evidence directory is not empty'
IFS=: read -r -a libraries <<< "$NINFER_LIB"
[[ $NINFER_LIB != :* && $NINFER_LIB != *: && $NINFER_LIB != *::* ]] || fail 'NINFER_LIB has an empty search entry'
for directory in "${libraries[@]}"; do
    [[ $directory == /* && -d $directory ]] || fail "invalid library directory: $directory"
done
for directory in "$BUNDLE" "$ADAPTER_DIR"; do
    [[ -s $directory/SHA256SUMS ]] || fail "missing build receipt: $directory/SHA256SUMS"
    (cd "$directory" && sha256sum -c SHA256SUMS) || fail "build checksum failure: $directory"
done
current_binding=
if [[ $CURRENT_INPUTS == 1 ]]; then
    command -v python3 >/dev/null || fail 'current attestation requires python3'
    [[ ${PTX:-} == /* && -f $PTX && -s $PTX ]] || fail 'current attestation requires explicit absolute PTX'
    notes=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
    current_check() {
        python3 -B "$notes/current-parity-attestation-check.py" \
            "$CURRENT_POLICY_ATTESTATION" "$CURRENT_POLICY_ATTESTATION_SHA256" "$BUNDLE" "$TREE" "$PTX"
    }
    current_binding=$(current_check) || fail 'current input attestation rejected'
    source_revision=$(jq -er .source_revision <<< "$current_binding")
else
    PTX="$BUNDLE/probes.ptx"
    IFS= read -r source_revision < "$BUNDLE/SOURCE_REVISION"
    [[ $source_revision == "$LEGACY_REV" ]] || fail "bundle SOURCE_REVISION must equal $LEGACY_REV"
fi
[[ -x $BUNDLE/xtask && -s $PTX && -x $ADAPTER_DIR/ninfer_parity_adapter ]] || fail 'missing runtime executable/PTX/adapter'
[[ $(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" rev-parse HEAD) == "$PIN" ]] || fail 'wrong NInfer revision'
[[ -z $(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" status --porcelain) ]] || fail 'NInfer checkout is dirty'
# Existing final-parity-gen.sh source-tree hash convention, without old quality relabeling.
hash() { sha256sum "$1" | cut -d' ' -f1; }
ours_tree=$(cd "$TREE" && find crates/mesh-specialize/src crates/mesh-specialize/reference tools/xtask/src \
    -type f -name '*.rs' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
ninfer_tree=$(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" archive HEAD | sha256sum | cut -d' ' -f1)
if [[ $CURRENT_INPUTS == 1 ]]; then
    [[ $ours_tree == "$(jq -er .source_tree_sha256 <<< "$current_binding")" ]] || fail 'attested source-tree digest differs'
fi
jq -e --arg rev "$source_revision" --arg pin "$PIN" --arg ot "$ours_tree" --arg nt "$ninfer_tree" \
    --arg exe "$(hash "$BUNDLE/xtask")" --arg ptx "$(hash "$PTX")" \
    --arg ninfer_exe "$(hash "$NINFER_XTASK")" --arg identity "$SPECULATIVE_IDENTITY" \
    --arg receipt "$(hash "$BUNDLE/SHA256SUMS")" --arg ar "$(hash "$ADAPTER_DIR/SHA256SUMS")" \
    --arg lib "$(hash "$NINFER_ENGINE_LIB")" --arg model "$(hash "$ARTIFACT")" '
    .schema=="ninfer-parity-v2" and .claim=="final-engine-parity" and
    .speculative_identity==$identity and .pairs==7 and
    .builds.ours.source_revision==$rev and .builds.ours.source_tree_sha256==$ot and
    .builds.ours.executable_sha256==$exe and .builds.ours.ptx_sha256==$ptx and
    .builds.ours.build_receipt_sha256==$receipt and
    .builds.ninfer.source_revision==$pin and .builds.ninfer.source_tree_sha256==$nt and
    .builds.ninfer.executable_sha256==$ninfer_exe and .builds.ninfer.ptx_sha256==$lib and
    .builds.ninfer.build_receipt_sha256==$ar and
    all(.builds[]; .model_sha256==$model) and
    ([.cells[].key.profile]|unique)==["bf16-mtp1","bf16-mtp4","bf16-off","fastest","fp8-mtp1","fp8-mtp4","fp8-off"] and
    ([.cells[].key.input_tokens]|unique)==[106,512,2048,8192,32767] and
    ([.cells[].key]|unique|length)==35 and (.cells|length)==35 and
    all(.cells[]; .output_tokens==256 and (.prompt_token_ids|length)==.key.input_tokens and
        .resolved.capacity==40960 and .resolved.chunk_rows==2048 and .resolved.graph=="auto" and
        .resolved.allow_prefix_identity==false and
        (if (.key.profile|endswith("-off")) then .resolved.mtp_depth==0 and .resolved.head=="full"
         else (.resolved.mtp_depth==1 or .resolved.mtp_depth==4) and .resolved.head=="optimized" end))
    ' "$MANIFEST_SRC" >/dev/null || fail 'manifest does not bind the supplied build and requested matrix'
listed=$(jq -Rn --arg name ninfer_parity_adapter '
    [inputs | split("  ") | select(length==2 and .[1]==$name) | .[0]]
    | if length==1 then .[0] else error("adapter receipt entry missing/duplicated") end
    ' < "$ADAPTER_DIR/SHA256SUMS")
[[ $listed == "\"$(hash "$ADAPTER_DIR/ninfer_parity_adapter")\"" ]] || fail 'adapter receipt does not bind its binary'
check_quality "$COLLECTION_ONLY" "$QUALITY_SRC" "$MANIFEST_SRC" || fail 'quality admission failed'
# All planner defaults that choose runtime files are explicitly overridden.
export OURS_XTASK="$BUNDLE/xtask" NINFER_XTASK PTX
export ADAPTER="$ADAPTER_DIR/ninfer_parity_adapter" MANIFEST_SRC ARTIFACT JOB_TMP NINFER_LIB
bash "$PLAN" gen "$ROOT"
cmp "$MANIFEST_SRC" "$ROOT/manifest.json" || fail 'planner changed the supplied manifest'
archive_quality "$COLLECTION_ONLY" "$QUALITY_SRC" "$ROOT"
bash "$PLAN" check "$ROOT"
if [[ $CURRENT_INPUTS == 1 ]]; then
    final_binding=$(current_check) || fail 'current input attestation changed during preparation'
    [[ $final_binding == "$current_binding" ]] || fail 'current input binding changed during preparation'
    (set -o noclobber; printf '%s\n' "$current_binding" > "$ROOT/current-input-attestation-binding.json")
fi
(
    cd "$ROOT"
    if [[ $COLLECTION_ONLY == 1 ]]; then
        sha256sum manifest.json commands.json quality.json quality-pending.json > INPUTS.sha256
    else
        sha256sum manifest.json commands.json quality.json > INPUTS.sha256
    fi
    if [[ $CURRENT_INPUTS == 1 ]]; then
        sha256sum current-input-attestation-binding.json >> INPUTS.sha256
    fi
)
printf 'PREPARATION_ONLY root=%s revision=%s\n' "$ROOT" "$source_revision"
if [[ $COLLECTION_ONLY == 1 ]]; then
    printf 'COLLECTION_ONLY quality=pending receipt=%s/quality-pending.json\n' "$ROOT"
    printf 'With all receipts valid and other gates passing, final nonzero exit INCOMPLETE is expected: quality is missing.\n'
    printf 'Only final parity-gate with genuine complete current-source quality can complete C2; speculative token-ID identity remains outstanding.\n'
fi
printf 'Parent must verify quality coverage, live identities, fastest choice, and frozen-tool admission before launch.\n'
printf 'Launch (parent only; takes GPU lock):\n'
printf 'OURS_XTASK=%q NINFER_XTASK=%q PTX=%q EXPECTED_NINFER_HEAD=%q NINFER_SOURCE_ROOT=%q bash %q %q\n' \
    "$OURS_XTASK" "$NINFER_XTASK" "$PTX" "$PIN" "$NINFER_SOURCE_ROOT" "$RUN_PARITY" "$ROOT"
