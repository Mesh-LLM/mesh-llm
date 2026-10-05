#!/usr/bin/env bash
# Matched Ninfer measurements: MTP0 bf16/fp8 KV, MTP4 fp8 KV, plus sliced perplexity.
# Stops the deployed service only if active and restores exactly that state.
set -euo pipefail
export GIT_PAGER=cat PAGER=cat TERM=xterm
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
trial_dir=$1
ninfer=/home/ndizazzo/dev/oss/ninfer
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
xtask=/home/ndizazzo/dev/mesh/mesh-llm/target/release/xtask
mkdir "$trial_dir"
cd "$trial_dir"
initial_active=$(systemctl --user is-active ninfer-qwen38.service || true)
printf '%s\n' "$initial_active" > service-before.txt
systemctl --user show ninfer-qwen38.service -p MainPID -p ActiveEnterTimestamp >> service-before.txt
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > processes-before.csv
date --iso-8601=seconds > start-time.txt
sha256sum "$ninfer/build/apps/ninfer-serve" "$ninfer/build/apps/ninfer-perplexity" "$model" "$xtask" > hashes.txt
git -C "$ninfer" rev-parse HEAD > ninfer-source-head.txt
git -C "$ninfer" status --short > ninfer-source-status.txt
server_pid= sampler_pid=
stop_server() {
  if test -n "$server_pid"; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 40); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}
cleanup() {
  result=$?
  trap - EXIT
  set +e
  stop_server
  if test -n "$sampler_pid"; then kill "$sampler_pid" 2>/dev/null; wait "$sampler_pid" 2>/dev/null; fi
  healthy=1
  if test "$initial_active" = active; then
    systemctl --user start ninfer-qwen38.service
    healthy=0
    for _ in $(seq 1 120); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if test "$code" = 200; then healthy=1; break; fi
      sleep 1
    done
  else
    code=not-restored-initially-inactive
  fi
  systemctl --user show ninfer-qwen38.service -p ActiveState -p MainPID -p ActiveEnterTimestamp > service-after.txt
  printf '%s\n' "$code" > health-after.txt
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > processes-after.csv
  date --iso-8601=seconds > end-time.txt
  cat service-after.txt health-after.txt processes-after.csv
  if test "$healthy" != 1; then exit 99; fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if test "$initial_active" = active; then systemctl --user stop ninfer-qwen38.service; fi
(while true; do date --iso-8601=seconds; nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.gr,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; uptime; sleep 2; done) > process-samples.log 2>&1 &
sampler_pid=$!
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.free,pstate,clocks.gr,clocks.mem,power.draw,power.limit --format=csv > gpu-before.csv
NINFER_TRIAL_KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
export NINFER_TRIAL_KEY

run_config() {
  local name=$1; shift
  printf '%s %s\n' "$name" "$*" >> server-configs.txt
  CUDA_VISIBLE_DEVICES=0 setsid "$ninfer/build/apps/ninfer-serve" "$model" --host 127.0.0.1 --port 18235 \
    --device 0 --max-context 40960 --kv-capacity 40960 --max-concurrency 1 --prefill-chunk 2048 \
    --no-prefix-reuse --greedy --no-thinking --default-max-tokens 256 \
    --request-log-jsonl "$trial_dir/$name-requests.jsonl" --api-key "$NINFER_TRIAL_KEY" "$@" \
    > "$name-server.log" 2>&1 &
  server_pid=$!
  local ok=0
  for _ in $(seq 1 300); do
    if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
    if test "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18235/health)" = 200; then ok=1; break; fi
    sleep 1
  done
  test "$ok" = 1 || { echo "server $name failed to start"; tail -20 "$name-server.log"; return 1; }
  nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader > "$name-gpu-loaded.csv"
  timeout 1600 "$xtask" specialize baseline --plan "$work/ninfer-plan.json" --output "$trial_dir/$name" > "$name-runner.log" 2>&1
  stop_server
}

run_config mtp0-bf16 --kv-dtype bf16
run_config mtp4-fp8 --kv-dtype fp8 --spec mtp --draft-tokens 4 --lm-head-draft

