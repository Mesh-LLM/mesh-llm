#!/usr/bin/env bash
# Parent GPU queue only: RUNNER_E=... RUNNER_SHA256=... MANIFEST=... bash script RT NEW_OUT
# Captures six additional checks only. This does not complete the 28-check operator row.
set -euo pipefail

validate_report() {
    jq -es '
      def guards:
        [paths as $p | select(($p[-1] | type) == "string") |
         select($p[-1] | test("guard|intact|untouched|unchanged")) |
         select((getpath($p) | type) == "boolean") |
         {path:$p, value:getpath($p)}];
      def omitted_valid:
        all((., (paths(objects) as $p | getpath($p))) | select(has("omitted_plane_untouched"));
          (.omitted_plane_untouched | type) == "boolean" and
          .guards == true and .bitwise_byte_mismatches == 0);
      if length != 1 or (.[0] | type) != "object" then error("one report object required")
      else .[0] | guards as $g |
        {all_passed:(.all_passed == true), omitted_plane_checks_valid:omitted_valid,
         guard_fields:$g,
         guards_valid:all($g[]; .path[-1] == "omitted_plane_untouched" or .value == true)} |
        . + {passed:(.all_passed and .omitted_plane_checks_valid and .guards_valid)}
      end | select(.passed == true)
    ' "$1"
}

if [[ ${1:-} == --validate-report && $# == 2 ]]; then
    validate_report "$2"
    exit
fi
[[ $# == 2 ]] || { printf 'usage: RUNNER_E=... RUNNER_SHA256=... MANIFEST=... bash %s RT NEW_OUT\n' "$0" >&2; exit 2; }
RT=$(realpath -e "$1")
DEST=$2
E=${RUNNER_E:?reviewed runner overlay required}
RUNNER_SHA256=${RUNNER_SHA256:?reviewed runner SHA-256 required}
MANIFEST=${MANIFEST:?archived parity-run manifest required}
[[ $DEST == /* && $E == /* && $MANIFEST == /* && $RUNNER_SHA256 =~ ^[0-9a-f]{64}$ ]] || exit 2
E=$(realpath -e "$E")
MANIFEST=$(realpath -e "$MANIFEST")
SCRIPT=$(realpath -e "$0")
PARENT=$(realpath -e "$(dirname "$DEST")")
EVIDENCE=$(realpath -e "$RT/evidence")
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || exit 2
[[ $(basename "$DEST") != . && $(basename "$DEST") != .. ]] || exit 2
OUT="$PARENT/$(basename "$DEST")"
[[ ! -e $OUT && ! -L $OUT ]] || { printf 'output exists: %s\n' "$OUT" >&2; exit 2; }
BUNDLE="$RT/attention-bundle-d712954489"
X="$BUNDLE/xtask"
PTX="$BUNDLE/probes.ptx"
REV=d7129544895bf001b2882e4f929a379fc3e58433
for f in "$X" "$PTX" "$BUNDLE/SHA256SUMS" "$BUNDLE/SOURCE_REVISION" "$MANIFEST" "$E/run-qualification.sh"; do
    [[ -f $f && -r $f && -s $f ]] || { printf 'missing input: %s\n' "$f" >&2; exit 2; }
done
[[ -x $X ]] || exit 2
runner_hash=$(sha256sum "$E/run-qualification.sh"); runner_hash=${runner_hash%% *}
[[ $runner_hash == "$RUNNER_SHA256" ]] || { printf 'runner digest mismatch\n' >&2; exit 2; }
# The reviewed runner is sourced for its read-only snapshot helpers, not executed.
# shellcheck source=/dev/null
source "$E/run-qualification.sh"
for helper in snapshot_environment clear_specialize_environment; do declare -F "$helper" >/dev/null; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x -w 86400 9
[[ ! -e $OUT && ! -L $OUT ]] || exit 2
umask 077
mkdir "$OUT"
observed=0
inputs_ready=0
finish() {
    local rc=$? post=0 inventory_failed=0
    trap - EXIT
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || post=1
        cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || post=1
        cmp -s "$OUT/comfy-before.txt" "$OUT/comfy-after.txt" || post=1
    fi
    if [[ $inputs_ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
        (cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-recheck.log" 2>&1 || post=1
    fi
    (( post == 0 )) || rc=2
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    python3 - "$OUT" <<'PY' || inventory_failed=1
import hashlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
excluded = {'home', 'tmp', 'cuda-cache', 'cache'}
with (root / 'evidence.sha256').open('x') as out:
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or rel.parts[0] in excluded or rel.name == 'evidence.sha256':
            continue
        h = hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                h.update(block)
        out.write(f'{h.hexdigest()}  {rel}\n')
PY
    if (( inventory_failed )); then printf '2\n' > "$OUT/runner.exit-code"; rc=2; fi
    exit "$rc"
}
trap finish EXIT
observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
clear_specialize_environment
for key in ${!MESH_@}; do unset "$key"; done
mkdir "$OUT/home" "$OUT/tmp" "$OUT/cuda-cache" "$OUT/cache"
sha256sum "$SCRIPT" "$E/run-qualification.sh" "$X" "$PTX" "$BUNDLE/SHA256SUMS" \
    "$BUNDLE/SOURCE_REVISION" "$MANIFEST" > "$OUT/inputs.sha256"
inputs_ready=1
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.log" 2>&1
[[ $(<"$BUNDLE/SOURCE_REVISION") == "$REV" ]] || { printf 'source revision mismatch\n' >&2; exit 2; }
xhash=$(sha256sum "$X"); xhash=${xhash%% *}
phash=$(sha256sum "$PTX"); phash=${phash%% *}
bhash=$(sha256sum "$BUNDLE/SHA256SUMS"); bhash=${bhash%% *}
jq -es --arg rev "$REV" --arg x "$xhash" --arg p "$phash" --arg b "$bhash" '
    length == 1 and .[0].builds.ours.source_revision == $rev and
    .[0].builds.ours.executable_sha256 == $x and .[0].builds.ours.ptx_sha256 == $p and
    .[0].builds.ours.build_receipt_sha256 == $b' "$MANIFEST" > "$OUT/manifest-binding.json"
ENV_VARS=("HOME=$OUT/home" 'PATH=/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin'
    'CUDA_VISIBLE_DEVICES=0' "TMPDIR=$OUT/tmp" "CUDA_CACHE_PATH=$OUT/cuda-cache" "XDG_CACHE_HOME=$OUT/cache")
printf '%s\n' "${ENV_VARS[@]}" > "$OUT/environment.txt"
printf '%s\n' verify-attention-mma-check fp8-prefill-mainloop-check prefill-fused-quant-check \
    native-mtp-q8-fc-mma-check mtp-ops-check fp8-swiglu-tma-check > "$OUT/checks.txt"
printf '%s\n' 'Six independent operator receipts only; no model timing, 28-check row, or qualification claim.' > "$OUT/scope.txt"
failed=0
while IFS= read -r op; do
    args=("$X" specialize "$op" --ptx "$PTX" --device 0 --output "$OUT/$op.json")
    printf '%q ' env -i "${ENV_VARS[@]}" "${args[@]}" > "$OUT/$op.command"
    printf '\n' >> "$OUT/$op.command"
    rc=0
    env -i "${ENV_VARS[@]}" "${args[@]}" > "$OUT/$op.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$op.exit-code"
    (( rc == 0 )) || failed=1
    validation_rc=0
    validate_report "$OUT/$op.json" > "$OUT/$op.validation.json" 2> "$OUT/$op.validation.log" || validation_rc=$?
    printf '%s\n' "$validation_rc" > "$OUT/$op.validation-exit-code"
    (( validation_rc == 0 )) || failed=1
done < "$OUT/checks.txt"
if (( failed )); then printf 'one or more operator checks failed; retained in %s\n' "$OUT" >&2; exit 1; fi
printf 'six operator receipts captured: %s\n' "$OUT"
