#!/usr/bin/env bash
# chain0.sh ROOT: stage-3 Phase 0 on Carrack GPU0. Fail-soft; every step prints a CHAIN line.
set -uo pipefail
R=$(cd "$1" && pwd)
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/chain0.console.log" 2>&1
A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
X="$R/base/bundle/xtask"; P="$R/base/bundle/probes.ptx"
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
SERVE=$NI/build-dev/apps/ninfer-serve; PPL=$NI/build-dev/apps/ninfer-perplexity
WORK=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
CORPUS=$WORK/ppl-slice/manifest.json
NSYS=/usr/bin/nsys
MR="$R/runner"
FAST="MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_SESSION_ZERO=device MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk"
NBASE_PORT() { echo "--host 127.0.0.1 --port $1 --device 0 --max-context 40960 --context-capacity auto --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --temperature 0 --no-thinking --max-tokens 256"; }
NFAST="--kv-dtype fp8 --spec mtp --draft-tokens 4 --proposal-head optimized"
printf 'CHAIN0 start %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/state/services-before-chain0.txt"
docker ps -a --format '{{.Names}} {{.Status}}' > "$R/state/containers-before-chain0.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo 'CHAIN0 lock-timeout'; exit 98; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 30000 ] || { printf 'CHAIN0 gpu-busy free_mib=%s\n' "$free"; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; exit 97; }

# 1) NInfer quality references at the dev head
mkdir -p "$R/ppl"
sha256sum "$PPL" "$SERVE" "$A" > "$R/ppl/hashes.txt"; git -C "$NI" rev-parse HEAD > "$R/ppl/ninfer-head.txt"
for kv in bf16 fp8; do
  out="$R/ppl/ppl-$kv-c512-s256"; rc=0
  CUDA_VISIBLE_DEVICES=0 timeout 3600 "$PPL" "$A" --corpus "$CORPUS" --context 512 --stride 256 --kv-dtype "$kv" --device 0 --output "$out" > "$out.stdout" 2> "$out.stderr" || rc=$?
  printf 'CHAIN0 ppl-%s rc=%s\n' "$kv" "$rc"
done
exec 9>&-

# 2) matched run vs the dev head (runner takes the lock itself)
rc=0
R="$R/base/src" OURS_XTASK="$X" PTX="$P" NINFER="$NI" NINFER_XTASK="$X" EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559 \
  NINFER_BASE_ARGS="$(NBASE_PORT 18235)" NINFER_FASTEST_ARGS="$NFAST" \
  REPS=7 FP8_KV_OURS=on CONFIGS="mtp0-bf16 mtp4-bf16 mtp4-fp8 fastest" \
  INPUTS="pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767" \
  OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" \
  bash "$MR/run-matched.sh" "$R/matched" > "$R/matched.console.log" 2>&1 || rc=$?
printf 'CHAIN0 matched rc=%s %s\n' "$rc" "$(date --iso-8601=seconds)"

# 3) profiles (prefill: speculation off; round: MTP4 fastest, 256 tokens)
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo 'CHAIN0 lock-timeout-2'; exit 98; }
PF="$R/profile"; mkdir -p "$PF"
python3 - "$WORK" "$PF" "$R/matched/frozen/ninfer-plan.json" <<'PY'
import json, sys, pathlib
work, out, plan = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), json.loads(pathlib.Path(sys.argv[3]).read_text())
for p in json.loads((work / 'matched-prompts.json').read_text())['prompts']:
    if p['name'] in ('pg19-8k', 'wiki-32k'):
        (out / f"{p['name']}.ids").write_text(','.join(map(str, p['tokens'])))
        body = next(r['body'] for r in plan['requests'] if r['id'] == f"{p['name']}-r1")
        for n in (1, 256):
            b = dict(body, max_tokens=n, temperature=0, presence_penalty=0.0, frequency_penalty=0.0)
            (out / f"{p['name']}-{n}.json").write_text(json.dumps(b))
PY
KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
ninfer_nsys() { # tag kvargs ntok prompt
  local tag=$1 args=$2 n=$3 prompt=$4 rc=0 ok=0 port=18236 srv
  CUDA_VISIBLE_DEVICES=0 timeout 1800 "$NSYS" profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true --output "$PF/$tag" "$SERVE" "$A" $(NBASE_PORT $port) $args \
    --chat-template "$R/matched/frozen/chat_template.jinja" --api-key "$KEY" --request-log-jsonl "$PF/$tag.requests.jsonl" > "$PF/$tag.server.log" 2>&1 &
  local nsys_pid=$!
  for _ in $(seq 1 300); do kill -0 $nsys_pid 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:$port/health)" = 200 ] && { ok=1; break; }; sleep 1; done
  if [ $ok = 1 ]; then for pass in warmup timed; do
      curl -s --max-time 900 -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" -d @"$PF/$prompt-$n.json" http://127.0.0.1:$port/v1/chat/completions > "$PF/$tag.$pass.json" || rc=$?
    done; else rc=97; fi
  srv=$(pgrep -f "^$SERVE " | head -1)
  [ -n "$srv" ] && kill -TERM "$srv"
  for _ in $(seq 1 120); do kill -0 $nsys_pid 2>/dev/null || break; sleep 1; done
  [ -n "$srv" ] && kill -KILL "$srv" 2>/dev/null
  wait $nsys_pid
  [ -f "$PF/$tag.nsys-rep" ] || rc=96
  printf 'CHAIN0 %s rc=%s\n' "$tag" "$rc"
}
for kv in fp8 bf16; do for prompt in pg19-8k wiki-32k; do
  extra="MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk"
  [ $kv = fp8 ] && extra="$extra MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on"
  rc=0
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_SPECULATION=off \
    MESH_SPECIALIZE_SESSION_ZERO=device $extra MESH_SPECIALIZE_STREAM_PROFILE=prefill MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
    timeout 3600 "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$PF/$prompt.ids" --output-tokens 2 \
    --repetitions 1 --ptx "$P" --device 0 --output "$PF/ours-$kv-$prompt.json" --capacity 40960 > "$PF/ours-$kv-$prompt.log" 2>&1 || rc=$?
  printf 'CHAIN0 ours-prefill-%s-%s rc=%s\n' "$kv" "$prompt" "$rc"
  ninfer_nsys "ninfer-$kv-$prompt" "--kv-dtype $kv" 1 "$prompt"
done; done
# round profiles: ours under nsys (graphs on, node trace), plus the per-launch verify/decode tables (graphs off)
for prompt in pg19-8k wiki-32k; do
  rc=0
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 $FAST \
    timeout 3600 "$NSYS" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$PF/ours-round-$prompt" "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$PF/$prompt.ids" --output-tokens 256 \
    --repetitions 1 --ptx "$P" --device 0 --output "$PF/ours-round-$prompt.json" --capacity 40960 > "$PF/ours-round-$prompt.log" 2>&1 || rc=$?
  printf 'CHAIN0 ours-round-%s rc=%s\n' "$prompt" "$rc"
  for mode in verify decode; do
    rc=0
    env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 $FAST MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off \
      MESH_SPECIALIZE_STREAM_PROFILE=$mode MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
      timeout 3600 "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$PF/$prompt.ids" --output-tokens 2 \
      --repetitions 1 --ptx "$P" --device 0 --output "$PF/ours-$mode-$prompt.json" --capacity 40960 > "$PF/ours-$mode-$prompt.log" 2>&1 || rc=$?
    printf 'CHAIN0 ours-%s-%s rc=%s\n' "$mode" "$prompt" "$rc"
  done
  ninfer_nsys "ninfer-round-$prompt" "$NFAST" 256 "$prompt"
done
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/state/services-after-chain0.txt"
printf 'CHAIN0_EXIT %s\n' "$(date --iso-8601=seconds)"
