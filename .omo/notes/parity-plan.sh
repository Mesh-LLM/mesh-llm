#!/usr/bin/env bash
# 490-slot command plan (7 pairs x 35 cells x 2 sides) for run-parity.sh / `xtask specialize parity-run`.
#
#   bash parity-plan.sh gen ROOT       write ROOT/manifest.json + ROOT/commands.json (ROOT must be a new/empty dir,
#                                      run on Carrack). Does NOT write quality.json (see gaps in parity-manifest.md).
#   bash parity-plan.sh check ROOT     structural re-check of ROOT/commands.json (jq only, no xtask, no GPU).
#   bash parity-plan.sh dry-run        CPU-only: full xtask admission of all 490 jobs against a stub executable
#                                      (/usr/bin/true) in a temp root. No GPU, no CUDA, no model load.
#
# GPU queue (parent), after `gen` and after ROOT/quality.json exists:
#   OURS_XTASK=$RT/fp8-r80-bundle/xtask PTX=$RT/nvfp4-depth1-bundle/probes.ptx NINFER_XTASK=$RT/fp8-r80-bundle/xtask \
#   EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559 NINFER_SOURCE_ROOT=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b \
#   bash <repo>/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-parity.sh ROOT
# run-parity.sh itself takes /tmp/mesh-specialize-gpu0.lock and refuses an existing ROOT/parity.json or ROOT/parity-run.
set -euo pipefail

RT=${RT:-/home/ndizazzo/dev/mesh/worktrees/parity4-20261025}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
MANIFEST_SRC=${MANIFEST_SRC:-$HERE/parity-manifest.json}
OURS_XTASK=${OURS_XTASK:-$RT/fp8-r80-bundle/xtask}
NINFER_XTASK=${NINFER_XTASK:-$RT/fp8-r80-bundle/xtask}
PTX=${PTX:-$RT/nvfp4-depth1-bundle/probes.ptx}
ARTIFACT=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
ADAPTER=${ADAPTER:-$RT/ninfer-adapter-20261026/ninfer_parity_adapter}
NINFER_LIB=${NINFER_LIB:-/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/lib:/opt/cuda/targets/x86_64-linux/lib}
JOB_TMP=${JOB_TMP:-$RT/tmp/parity-plan-jobs}

# Jobs: pair-major, then cell; within a pair the two sides are adjacent; even pairs run ours first, odd pairs NInfer first.
read -r -d '' JQ_PLAN <<'JQ' || true
def spec($d): if $d == 0 then "off" else "mtp\($d)" end;
def job($c; $p; $pos):
  (($p % 2) == 0) as $even
  | (if ($pos == 0) == $even then "ours" else "ninfer" end) as $side
  | ($root + "/parity-run/receipts/" + $c.profile + "-" + ($c.n | tostring) + "/pair" + ($p | tostring) + "-" + $side) as $dir
  | { cell: {profile: $c.profile, input_tokens: $c.n}, side: $side, pair: $p, pair_position: $pos,
      receipt_directory: $dir }
    + (if $side == "ours" then
        { executable: $ours_x,
          args: ["specialize","parity-bench-ours","--manifest",($root+"/manifest.json"),"--profile",$c.profile,
                 "--input-tokens",($c.n|tostring),"--pair",($p|tostring),"--pair-position",($pos|tostring),
                 "--artifact",$artifact,"--ptx",$ptx,"--output",$dir],
          env: [["CUDA_VISIBLE_DEVICES","0"],["PATH","/usr/bin:/bin:/opt/cuda/bin"],["HOME",$home],["TMPDIR",$jobtmp],["CUDA_CACHE_PATH",($jobtmp+"/cuda")],
                ["XDG_CACHE_HOME",($jobtmp+"/cache")],
                ["MESH_SPECIALIZE_EXECUTION","stream"],["MESH_SPECIALIZE_STREAM_MAX_ROWS","2048"],
                ["MESH_SPECIALIZE_BENCH_TIMING","raw-ids-v2"],["MESH_SPECIALIZE_SPECULATION",spec($c.d)],
                ["MESH_SPECIALIZE_KV_DTYPE",$c.kv],["MESH_SPECIALIZE_DECODE_GRAPH","auto"],
                ["MESH_SPECIALIZE_VERIFY_GRAPH","auto"],["MESH_SPECIALIZE_CANONICAL_TARGET","off"]] }
      else
        { executable: $ninfer_x,
          args: ["specialize","parity-bench-ninfer","--manifest",($root+"/manifest.json"),"--profile",$c.profile,
                 "--input-tokens",($c.n|tostring),"--pair",($p|tostring),"--pair-position",($pos|tostring),
                 "--artifact",$artifact,"--adapter",$adapter,"--library-path",$nlib,"--output",$dir],
          env: [["CUDA_VISIBLE_DEVICES","0"],["PATH","/usr/bin:/bin:/opt/cuda/bin"],["HOME",$home],["TMPDIR",$jobtmp]] }
      end);
{ schema: "ninfer-parity-commands-v1",
  jobs: [ range(0; 7) as $p | $cells[] as $c | range(0; 2) as $pos | job($c; $p; $pos) ] }
JQ

gen() { # gen ROOT MANIFEST_FILE -> ROOT/manifest.json, ROOT/commands.json
    local root=$1 manifest=$2
    [[ -d $root && -z $(ls -A "$root") ]] || { echo "ROOT must be an existing empty directory" >&2; return 2; }
    root=$(cd "$root" && pwd -P)
    cp "$manifest" "$root/manifest.json"
    mkdir -p "$JOB_TMP/cuda" "$JOB_TMP/cache"
    local cells
    cells=$(jq -c '[.cells[] | {profile: .key.profile, n: .key.input_tokens, kv: .resolved.kv, d: .resolved.mtp_depth}]' "$root/manifest.json")
    jq -n --arg root "$root" --argjson cells "$cells" --arg ours_x "$OURS_XTASK" --arg ninfer_x "$NINFER_XTASK" \
        --arg artifact "$ARTIFACT" --arg ptx "$PTX" --arg adapter "$ADAPTER" --arg nlib "$NINFER_LIB" \
        --arg home "$HOME" --arg jobtmp "$JOB_TMP" "$JQ_PLAN" > "$root/commands.json"
    check "$root"
}

check() {
    local root=$1
    jq -e --arg root "$root" '
      .jobs as $j
      | (.schema == "ninfer-parity-commands-v1") and ($j | length) == 490 and
        ([$j[] | [.cell.profile, .cell.input_tokens, .side, .pair] | tojson] | unique | length) == 490 and
        ([$j[].cell.profile] | unique | length) == 7 and ([$j[].cell.input_tokens] | unique | length) == 5 and
        ([$j[].pair] | unique) == [0,1,2,3,4,5,6] and
        ([range(0; 490) | . as $i | $j[$i].pair_position == ($i % 2)] | all) and
        ([range(1; 490; 2) | . as $i | $j[$i].cell == $j[$i-1].cell and $j[$i].pair == $j[$i-1].pair
            and $j[$i].side != $j[$i-1].side] | all) and
        ([$j[] | (.pair_position == (if ((.pair % 2) == 0) == (.side == "ours") then 0 else 1 end))] | all) and
        ([$j[] | . as $x | (.executable | startswith("/")) and
            (.receipt_directory | startswith($root + "/parity-run/receipts/")) and
            (.args | index($x.receipt_directory)) != null] | all) and
        ([$j[].receipt_directory] | unique | length) == 490' \
      "$root/commands.json" >/dev/null \
      || { echo "commands.json structural check FAILED" >&2; return 1; }
    echo "PARITY_PLAN_STRUCTURE_OK jobs=$(jq '.jobs|length' "$root/commands.json") root=$root"
}

dry_run() {
    local xt=${DRY_XTASK:-$OURS_XTASK} stub tmp
    stub=$(readlink -f /usr/bin/true)
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/parity-plan-dry.XXXXXX")
    local hash; hash=$(sha256sum "$stub" | cut -d' ' -f1)
    # Same manifest, but both builds' executable hash = the stub, so xtask admits every job without touching a GPU.
    jq --arg h "$hash" '.builds.ours.executable_sha256=$h | .builds.ninfer.executable_sha256=$h' "$MANIFEST_SRC" > "$tmp/manifest.src.json"
    mkdir "$tmp/root"
    OURS_XTASK=$stub NINFER_XTASK=$stub JOB_TMP=$tmp/jobtmp gen "$tmp/root" "$tmp/manifest.src.json"
    printf '[]\n' > "$tmp/root/quality.json"
    local rc=0
    "$xt" specialize parity-run --manifest "$tmp/root/manifest.json" --commands "$tmp/root/commands.json" \
        --quality "$tmp/root/quality.json" --output "$tmp/root/parity-run" > "$tmp/run.log" 2>&1 || rc=$?
    echo "xtask parity-run rc=$rc (nonzero expected: stub produces no receipts)"
    # Admission passed iff the runner got as far as launching job 0 and failed on its receipts.
    jq -e '(.attempts | length) == 1 and .attempts[0].job_index == 0 and .attempts[0].exit_code == 0 and .attempts[0].success == true' \
        "$tmp/root/parity-run/runner-status.json" >/dev/null \
        || { echo "DRY-RUN FAILED: admission did not reach job 0"; cat "$tmp/run.log"; jq . "$tmp/root/parity-run/parity.json" || true; return 1; }
    echo "runner error after launch: $(jq -r '.error' "$tmp/root/parity-run/runner-status.json")"
    ls "$tmp/root/parity-run/attempts" | wc -l | xargs echo "attempt dirs launched (must be 1):"
    echo "PARITY_PLAN_DRY_RUN_ADMISSION_OK tmp=$tmp"
}

case ${1:-} in
    gen) [[ $# == 2 ]] || { sed -n 2,6p "$0"; exit 2; }; gen "$2" "$MANIFEST_SRC" ;;
    check) [[ $# == 2 ]] || exit 2; check "$(cd "$2" && pwd -P)" ;;
    dry-run) dry_run ;;
    *) sed -n 2,6p "$0"; exit 2 ;;
esac
