#!/usr/bin/env bash
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
# Parent-only GPU runner. The helper must never execute this script.
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-schedprefix
TARGET=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-schedprefix
X=$TARGET/debug/xtask
N=$ROOT/tmp/ninfer-adapter/ninfer_parity_adapter
[[ $# == 4 ]] || { printf 'usage: %s ARTIFACT PTX SEQUENCE_JSON PARITY_BINDINGS_JSON\n' "$0" >&2; exit 64; }
ARTIFACT=$1 PTX=$2 SEQUENCE=$3 BINDINGS=$4
E=$(mktemp -d /data/parity4-evidence-20261025/sched-prefix-XXXXXXXX)
cp "$SEQUENCE" "$E/sequence.json"
cp "$BINDINGS" "$E/parity-bindings.json"
CAPACITY=$(jq -er .capacity "$SEQUENCE")
OUTPUTS=$(jq -er .output_tokens "$SEQUENCE")
export MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_DECODE_GRAPH=off
export MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE=bf16
"$X" specialize qwen-request-sequence --artifact "$ARTIFACT" --sequence "$E/sequence.json" \
  --ptx "$PTX" --device 0 --output "$E/ours.json" 2>&1 | tee "$E/ours.log"
"$N" --artifact "$ARTIFACT" --tokens unused-in-sequence-mode --sequence "$E/sequence.json" \
  --device 0 --max-context "$CAPACITY" --prefill-chunk 2048 --kv bf16 --speculation 0 \
  --proposal-head full --output-tokens "$OUTPUTS" --temperature 0 --seed 0 \
  --allow-prefix-reuse true --stop none --warmup-output-tokens 2 --warmup 0 \
  --repetitions 1 --output "$E/ninfer.json" 2>&1 | tee "$E/ninfer.log"
OURS_HASH=$(sha256sum "$E/ours.json"); OURS_HASH=${OURS_HASH%% *}
NINFER_HASH=$(sha256sum "$E/ninfer.json"); NINFER_HASH=${NINFER_HASH%% *}
SOURCE=$ROOT/crates/mesh-specialize/src/kernels/cuda/stream_forward/request_sequence.rs
SOURCE_HASH=$(sha256sum "$SOURCE"); SOURCE_HASH=${SOURCE_HASH%% *}
for ROW in scheduler-executor prefix-reuse; do
  if [[ $ROW == scheduler-executor ]]; then
    MECHANISM=Scheduler/executor
    CHECKS='lifecycle cancellation fairness admission drain'
  else
    MECHANISM='Prefix reuse'
    CHECKS='identity-bound-restore suffix-continuation eviction in-flight-retirement'
  fi
  jq -n --arg mechanism "$MECHANISM" --arg checks "$CHECKS" --arg root "$E" \
    --arg ours "$OURS_HASH" --arg ninfer "$NINFER_HASH" --arg source "$SOURCE" \
    --arg source_hash "$SOURCE_HASH" --slurpfile parity "$E/parity-bindings.json" \
    '{schema:"ninfer-technique-comparison-v1",mechanism:$mechanism,
      reference_head:"2c94555b8a74c3feff25df8a50b767c22961e559",
      model_sha256:"74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82",
      evidence_root:$root,parity_inputs:$parity[0],
      implementation:[{path:$source,sha256:$source_hash,symbol:"request_sequence::run"}],
      runs:({ours:$ours,ninfer:$ninfer}|with_entries(.value={raw_sha256:.value,
        process_id:"/process_id",completed:"/completed",exit_code:"/exit_code",
        dispatch_count:"/dispatch_count",observed_cases:"/observed_cases"})),
      checks:($checks|split(" ")|map({key:.,value:{domain:.,
        procedure:"Retain raw observations; no pass from counts or source inspection alone",
        error_bound:0,direction:"cost",cases:[],
        incomplete_reason:"The pinned public NInfer adapter does not observe this full contract. See raw per-request and control results; no matched cost oracle is declared."}})|from_entries)}' \
    > "$E/$ROW-oracle.json"
  set +e
  "$X" specialize technique-runtime-report --row "$ROW" --ours "$E/ours.json" \
    --ninfer "$E/ninfer.json" --oracle "$E/$ROW-oracle.json" --output "$E/$ROW-runtime.json" \
    > "$E/$ROW-runtime.log" 2>&1
  RC=$?
  set -e
  [[ $RC != 0 ]] && jq -e '.result == "incomplete"' "$E/$ROW-runtime.json" >/dev/null
done
printf 'Evidence retained: %s\nBoth comparison rows are incomplete, not qualified.\n' "$E"
exit 2
