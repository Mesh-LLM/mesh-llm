#!/usr/bin/env bash
# Run the frozen raw-receipt command plan. Never starts or stops a service.
set -euo pipefail
[[ $# == 1 && -d $1 ]] || { printf 'usage: bash run-parity.sh ROOT\n' >&2; exit 2; }
ROOT=$(cd "$1" && pwd -P)
OUT="$ROOT/parity-run"
[[ ! -e "$ROOT/parity.json" && ! -e "$OUT" ]] || {
    printf 'parity output already exists; use a new evidence root\n' >&2; exit 2;
}
pin=2c94555b8a74c3feff25df8a50b767c22961e559
error='preflight did not complete'
finish() {
    local rc=$?
    if [[ ! -e "$ROOT/parity.json" ]]; then
        jq -n --arg error "$error" --argjson rc "$rc" \
            '{schema:"ninfer-parity-run-v1",complete:false,verdict:"INCOMPLETE",
              exit_code:$rc,errors:[$error]}' > "$ROOT/parity.json"
    fi
}
trap finish EXIT
for variable in OURS_XTASK PTX NINFER_XTASK EXPECTED_NINFER_HEAD NINFER_SOURCE_ROOT; do
    [[ -n ${!variable:-} ]] || { error="missing $variable"; exit 2; }
done
for variable in OURS_XTASK PTX NINFER_XTASK NINFER_SOURCE_ROOT; do
    [[ ${!variable} == /* && -e ${!variable} ]] || { error="invalid absolute $variable"; exit 2; }
done
[[ -x $OURS_XTASK && -x $NINFER_XTASK && -f $PTX ]] || {
    error='tool or PTX is not readable/executable'; exit 2;
}
[[ $EXPECTED_NINFER_HEAD == "$pin" && $(git -C "$NINFER_SOURCE_ROOT" rev-parse HEAD) == "$pin" ]] || {
    error='NInfer checkout differs from the required pin'; exit 2;
}
for file in manifest.json commands.json quality.json; do
    [[ -f "$ROOT/$file" ]] || { error="missing frozen $file"; exit 2; }
done
hash() { sha256sum "$1" | cut -d' ' -f1; }
jq -e --arg ours "$(hash "$OURS_XTASK")" --arg theirs "$(hash "$NINFER_XTASK")" \
    --arg ptx "$(hash "$PTX")" --arg pin "$pin" '
    .claim=="final-engine-parity" and .pairs==7 and
    .builds.ours.executable_sha256==$ours and .builds.ours.ptx_sha256==$ptx and
    .builds.ninfer.executable_sha256==$theirs and .builds.ninfer.source_revision==$pin and
    (.cells|length)==35 and all(.cells[];.output_tokens==256 and
        .resolved.capacity==40960 and .resolved.chunk_rows==2048 and
        .resolved.graph=="auto" and .resolved.allow_prefix_identity==false)' \
    "$ROOT/manifest.json" >/dev/null || { error='manifest build/matrix precheck failed'; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9 || { error='GPU0 lock unavailable'; exit 2; }
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]] || {
    error='comfyui-mcp must remain off'; exit 2;
}
error='matched command runner failed; inspect parity-run evidence'
runner_rc=0
"$OURS_XTASK" specialize parity-run --manifest "$ROOT/manifest.json" \
    --commands "$ROOT/commands.json" --quality "$ROOT/quality.json" --output "$OUT" || runner_rc=$?
[[ -f "$OUT/parity.json" ]] || { error='runner omitted parity.json'; exit 1; }
cp "$OUT/parity.json" "$ROOT/parity.json"
[[ $runner_rc == 0 ]] || exit "$runner_rc"
jq -e '.complete==true and .verdict=="PASS"' "$ROOT/parity.json" >/dev/null
