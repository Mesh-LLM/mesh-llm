run_child() {
  local tag=$1 role=$2 kind=$3 mode=${4:-off} tokens=${5:-} rc=0 start end
  local -a argv flags=() envs=(CUDA_VISIBLE_DEVICES=0)
  while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
  if [[ $role == on ]]; then envs+=(MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN=loads-first); fi
  if [[ $kind == score ]]; then
    envs+=(MESH_SPECIALIZE_SCORE_LOGITS_HASH=on)
    scope=k17408-pairs-score-$role-$$
    scopes+=("$scope.scope")
    argv=(env "${envs[@]}" systemd-run --user --scope --unit="$scope" -p MemoryMax=16G timeout --kill-after=30s 7200 "$xtask" specialize qwen-model-score --artifact "$model" --streams "$streams" --context 512 --stride 256 --ptx "$ptx" --device 0 --output "$out/score-$role")
  else
    envs+=("MESH_SPECIALIZE_SPECULATION=$mode" MESH_SPECIALIZE_KV_DTYPE=bf16)
    argv=(env "${envs[@]}" timeout --foreground --kill-after=30s 1500 "$xtask" specialize qwen-model-bench --artifact "$model" --tokens "@$tokens" --output-tokens 256 --repetitions 1 --ptx "$ptx" --device 0 --output "$out/raw/$tag.json")
  fi
  group_receipt=$out/$tag.pgid
  printf 'RUN %s %s\n' "$tag" "$(date -Is)"
  start=$(date +%s.%N)
  setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$group_receipt" "${argv[@]}" > "$out/raw/$tag.log" 2>&1 &
  child_pid=$!
  wait "$child_pid" || rc=$?
  if [[ $kind == score ]]; then systemctl --user stop "$scope.scope" >> "$out/services.log" 2>&1 || true; fi
  stop_owned_group || rc=99
  child_pid=
  end=$(date +%s.%N)
  jq -n --argjson rc "$rc" --argjson start "$start" --argjson end "$end" --args '{rc:$rc,wall_seconds:($end-$start),environment:$ARGS.positional}' "${envs[@]}" > "$out/$tag.run.json"
  printf 'DONE %s rc=%s wall=%s\n' "$tag" "$rc" "$(jq -r .wall_seconds "$out/$tag.run.json")"
  if [[ $rc == 99 ]]; then exit 99; fi
  return 0
}
xtask=$R/bundle/xtask
ptx=$R/bundle/probes.ptx
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
streams=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
mkdir "$out/raw"
: > "$out/samples.jsonl"
run_child score-off off score
run_child score-on on score
evidence score
run_child pilot off bench off "$out/inputs/wiki-2k.txt"
evidence design
mapfile -t cells < "$out/cells.txt"
for ((rep=1; rep<=7; rep++)); do
  if ((rep % 2)); then
    order=AB; sides=(ninfer ours); selected=("${cells[@]}")
  else
    order=BA; sides=(ours ninfer); selected=()
    for ((i=${#cells[@]}-1; i>=0; i--)); do selected+=("${cells[$i]}"); done
  fi
  for cell in "${selected[@]}"; do
    cfg=${cell%%,*}; n=${cell##*=}; mode=${cfg%%-*}
    if [[ $mode == mtp0 ]]; then mode=off; fi
    if [[ $n == 512 ]]; then tokens=$out/inputs/pg19-512.txt; else tokens=$out/inputs/wiki-2k.txt; fi
    for pos in 0 1; do
      side=${sides[$pos]}
      if [[ $side == ninfer ]]; then role=off; else role=on; fi
      tag=$cfg-in$n-rep$rep-$role
      run_child "$tag" "$role" bench "$mode" "$tokens"
      python3 "$R/k17408-tools/k17408-evidence.py" sample "$side" "$cfg" "$n" "$rep" "$order" "$pos" "$tag"
    done
  done
  printf 'REP %s/7 complete\n' "$rep"
done
report_rc=0
python3 "$R/k17408-tools/stats.py" report --jsonl "$out/samples.jsonl" --expect-cells "$out/cells.txt" --out-md "$out/report.md" --out-json "$out/report.json" > "$out/report.log" 2>&1 || report_rc=$?
jq -n --argjson rc "$report_rc" '$rc' > "$out/report-exit.json"
gate_rc=0
python3 "$R/k17408-tools/report_gate.py" --report "$out/report.json" --samples "$out/samples.jsonl" --expect-cells "$out/cells.txt" --required-pairs 7 --out "$out/gate.json" > "$out/gate.log" 2>&1 || gate_rc=$?
jq -n --argjson rc "$gate_rc" '$rc' > "$out/gate-exit.json"
printf 'REPORT_EXIT=%s GATE_EXIT=%s\n' "$report_rc" "$gate_rc"
exit "$gate_rc"
