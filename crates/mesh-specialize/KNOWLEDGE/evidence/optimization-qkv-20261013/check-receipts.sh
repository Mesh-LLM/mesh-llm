#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 ]] || { printf 'usage: %s EXTRACTED_ROOT NEW_RESULT_JSON\n' "$0" >&2; exit 2; }
root=$1 result=$2
[[ -d $root && ! -e $result ]] || exit 2
run=$root/qkv-qualification-b
model=74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82
ptx=3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd
remote=/home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO
lengths=(9 11 12 25 63 64 65 127 128 129 511 512 513 2047 2048 2049 8192 32767)
hash_file() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
verify_role() {
  local stem=$1 length=$2 arm=$3 graph=$4 outputs=$5 tool=$6 profile=$7
  local tokens=$run/inputs/$length.txt
  jq -e --arg hash "$(hash_file "$tokens")" --arg arm "$arm" --arg graph "$graph" \
    --arg tool "$tool" --arg profile "$profile" --arg remote "$remote" \
    --arg stem "$stem" --arg length "$length" --arg outputs "$outputs" '
    .rc == 0 and .input_sha256 == $hash and .tool == $tool and
    (.env | index("CUDA_VISIBLE_DEVICES=0") != null and
      index("MESH_SPECIALIZE_SPECULATION=off") != null and
      index("MESH_SPECIALIZE_KV_DTYPE=bf16") != null and
      index("MESH_SPECIALIZE_EXECUTION=stream") != null and
      index("MESH_SPECIALIZE_FP8_PREFILL_TRIPLE="+$arm) != null and
      index("MESH_SPECIALIZE_DECODE_GRAPH="+$graph) != null and
      index("MESH_SPECIALIZE_VERIFY_GRAPH="+$graph) != null and
      index("MESH_SPECIALIZE_STREAM_PROFILE="+$profile) != null) and
    .argv == (["timeout","--foreground","--kill-after=30s",
      (if $tool == "none" then "1800" else "5400" end)] +
      (if $tool == "none" then [] else ["compute-sanitizer","--tool",$tool,"--error-exitcode","97"] end) +
      [$remote+"/bundle/xtask","specialize","qwen-model-bench","--artifact",
       "/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer","--tokens",
       "@"+$remote+"/qkv-qualification-b/inputs/"+$length+".txt","--output-tokens",$outputs,
       "--repetitions","1","--ptx",$remote+"/bundle/probes.ptx","--device","0","--output",
       $remote+"/qkv-qualification-b/"+$stem+".json","--capacity","40960"])
  ' "$run/$stem.run.json" >/dev/null
  jq -e --rawfile tokens "$tokens" --argjson count "$length" --argjson outputs "$outputs" \
    --arg graph "$graph" --arg model "$model" --arg ptx "$ptx" '
    def ids: split(",") | map(gsub("[[:space:]]"; "") | tonumber);
    .completed == true and (.error // null) == null and .configured_capacity == 40960 and
    .prompt_tokens == $count and .prompt_token_ids == ($tokens|ids) and
    .fixed_output_tokens == $outputs and .repetition_count == 1 and .speculation_mode == "off" and
    .execution.stream_forward.kv_dtype == "bf16" and .ptx_sha256 == $ptx and
    .model_source.source_sha256 == $model and (.repetitions|length) == 1 and
    (.repetitions[0] | .cursor_poisoned == false and .prefill_cursor_past == $count and
      .final_cursor_past == ($count+$outputs-1) and (.generated_token_ids|length) == $outputs) and
    (if $graph == "off" then .execution.stream_forward.decode_graph.mode == "off"
      else .execution.stream_forward.decode_graph.mode == "on" and
        .execution.stream_forward.decode_graph.replays > 0 end)
  ' "$run/$stem.json" >/dev/null
}
jq -e '.exit_code == 0 and .source_revision == "20315d79ba8bc74f1f7d35049638247335ff9e03" and
  .overlay_sha256 == "6b6b6fe7389faa13a96c587e1626e75a9eda7c174050e9f138e1f660df259ce4" and
  .gpu_used == false and .services_changed == false' "$root/evidence/task-exit.json" >/dev/null
jq -e '.required_build_steps_passed == true and .native_clippy_exit_code == 101 and
  .private_kernel_sources_included == false and .teacher_overlay_included == false' \
  "$root/evidence/build-result.json" >/dev/null
rg -q '^93e49c1e1ca2ed14efad016f30688edbbdf0667d6f9977ae0c9d16fee01eac05  .*/bundle/xtask$' \
  "$root/evidence/bundle-hashes.txt"
rg -q "^$ptx  .*/bundle/probes.ptx$" "$root/evidence/bundle-hashes.txt"
jq -e '.source_revision == "20315d79ba8bc74f1f7d35049638247335ff9e03" and
  .overlay_sha256 == "6b6b6fe7389faa13a96c587e1626e75a9eda7c174050e9f138e1f660df259ce4" and
  .capacity == 40960 and .output_tokens == 256 and .teacher_overlay == false and
  .private_kernels == false and .transient_peak_measured == false' "$run/manifest.json" >/dev/null
rg -q "^$model  /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer$" "$run/artifact-hashes.txt"
[[ $(hash_file "$run/inputs/32767.txt") == 7c0c7d151c87ee5d768285d01f1177129e53127f0e1b59cdb40e9e7a9486485b ]]
for length in "${lengths[@]}"; do
  jq -ne --rawfile full "$run/inputs/32767.txt" --rawfile selected "$run/inputs/$length.txt" \
    --argjson count "$length" '
    def ids: split(",") | map(gsub("[[:space:]]"; "") | tonumber);
    ($selected|ids) == (($full|ids)[:$count])' >/dev/null
  for arm in off on; do verify_role "identity-$length.$arm" "$length" "$arm" auto 256 none off; done
  jq -ne --slurpfile a "$run/identity-$length.off.json" --slurpfile b "$run/identity-$length.on.json" \
    '$a[0].repetitions[0].generated_token_ids == $b[0].repetitions[0].generated_token_ids' >/dev/null
done
for arm in off on; do verify_role "profile-512.$arm" 512 "$arm" off 2 none prefill; done
jq -e '[.stream_prefill_profile.kernels | .. | objects |
  select(.kernel? == "fp8_a8_prefill_tma_mxf8_triple" and .count > 0)] | length == 0' \
  "$run/profile-512.off.json" >/dev/null
jq -e '[.stream_prefill_profile.kernels | .. | objects |
  select(.kernel? == "fp8_a8_prefill_tma_mxf8_triple" and .count > 0)] | length > 0' \
  "$run/profile-512.on.json" >/dev/null
for tool in memcheck synccheck; do
  for graph in auto off; do
    stem=san-$tool-$graph
    verify_role "$stem" 128 on "$graph" 6 "$tool" off
    rg -q '^========= ERROR SUMMARY: 0 errors$' "$run/$stem.log"
    if rg -q '^========= ERROR SUMMARY: [1-9]' "$run/$stem.log"; then exit 1; fi
  done
done
[[ ! -e $run/task-exit.json && ! -e $run/cleanup.json && ! -e $run/result.json ]]
[[ ! -e $run/san-racecheck-auto.run.json && ! -e $run/san-racecheck-off.run.json ]]
shopt -s nullglob
pairs=("$run"/pair-*.run.json)
[[ ${#pairs[@]} == 0 ]]
jq -e '.exit_code == 0 and .restored == true and .owned_processes_stopped == true and
  .health_http == 200 and .original_run_verdict == "INCOMPLETE"' \
  "$root/qkv-recovery-20261013.iVvqSz/task-exit.json" >/dev/null
jq -n '{schema:"bounded-qkv-receipts-v1",qualification:"INCOMPLETE",identity_pairs_verified:18,
  generated_tokens_per_pair:256,capacity:40960,triple_dispatch:"VERIFIED",
  unfiltered_sanitizers_verified:["memcheck/graph","memcheck/eager","synccheck/graph","synccheck/eager"],
  racecheck:"INCOMPLETE",timing_pairs:0,quality:"NOTRUN",actual_transient_peak:"NOTRUN",
  allocation_inclusive_request_latency:"NOTRUN",lost_ssh_recovery:"VERIFIED",default_promotion:false}' > "$result"
exit 3
