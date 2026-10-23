#!/usr/bin/env bash
# usage: prefill-profile.sh ROOT  (needs ROOT/matched/frozen from the matched run)
set -uo pipefail
R=$(cd "$1" && pwd)
P="$R/prefill-profile"
mkdir -p "$P"
exec >>"$R/chain.console.log" 2>&1
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SERVE=/home/ndizazzo/dev/oss/ninfer/build/apps/ninfer-serve
WORK=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
X="$R/bundle/xtask"; PTX="$R/bundle/probes.ptx"
NSYS=/usr/bin/nsys
PORT=18236
BASE="--host 127.0.0.1 --port $PORT --device 0 --max-context 40960 --kv-capacity 40960 --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --greedy --no-thinking --default-max-tokens 1"

printf 'PP start %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$P/services-before.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 43200 9 || { echo 'PP lock-timeout'; exit 98; }
ACTIVE=$(awk '$2=="active"{print $1}' "$P/services-before.txt")
restore() {
  for u in $ACTIVE; do systemctl --user start "$u"; done
  for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$P/services-after.txt"
  printf 'PP_EXIT %s\n' "$(date --iso-8601=seconds)"
}
trap restore EXIT
for u in $ACTIVE; do systemctl --user stop "$u"; done

python3 - "$WORK" "$P" "$R/matched/frozen/ninfer-plan.json" <<'PY'
import json, sys, pathlib
work, out, plan = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), json.loads(pathlib.Path(sys.argv[3]).read_text())
for p in json.loads((work / 'matched-prompts.json').read_text())['prompts']:
    if p['name'] in ('pg19-8k', 'wiki-32k'):
        (out / f"{p['name']}.ids").write_text(','.join(map(str, p['tokens'])))
        body = next(r['body'] for r in plan['requests'] if r['id'] == f"{p['name']}-r1")
        body = dict(body, max_tokens=1, temperature=0, presence_penalty=0.0, frequency_penalty=0.0)
        (out / f"{p['name']}.json").write_text(json.dumps(body))
PY
KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')

for kv in fp8 bf16; do
  for prompt in pg19-8k wiki-32k; do
    tag="ours-$kv-$prompt"
    rc=0
    env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 \
      MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_SESSION_ZERO=device \
      $( [ $kv = fp8 ] && echo MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on ) \
      MESH_SPECIALIZE_STREAM_PROFILE=prefill MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
      timeout 3600 "$X" specialize qwen-model-bench --artifact "$MODEL" --tokens "@$P/$prompt.ids" \
      --output-tokens 2 --repetitions 1 --ptx "$PTX" --device 0 --output "$P/$tag.json" --capacity 40960 > "$P/$tag.log" 2>&1 || rc=$?
    printf 'PP %s rc=%s\n' "$tag" "$rc"

    tag="ninfer-$kv-$prompt"
    rc=0
    CUDA_VISIBLE_DEVICES=0 timeout 1800 "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=none --force-overwrite=true --output "$P/$tag" \
      "$SERVE" "$MODEL" $BASE --kv-dtype "$kv" --chat-template "$R/matched/frozen/chat_template.jinja" --api-key "$KEY" > "$P/$tag.server.log" 2>&1 &
    nsys_pid=$!
    ok=0
    for _ in $(seq 1 300); do
      kill -0 $nsys_pid 2>/dev/null || break
      [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:$PORT/health)" = 200 ] && { ok=1; break; }
      sleep 1
    done
    if [ $ok = 1 ]; then
      for pass in warmup timed; do
        curl -s --max-time 900 -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
          -d @"$P/$prompt.json" http://127.0.0.1:$PORT/v1/chat/completions > "$P/$tag.$pass.json" || rc=$?
      done
    else
      rc=97
    fi
    srv=$(pgrep -f "ninfer-serve $MODEL $BASE" | head -1)
    [ -n "$srv" ] && kill -INT "$srv"
    wait $nsys_pid
    [ -f "$P/$tag.nsys-rep" ] || rc=96
    printf 'PP %s rc=%s\n' "$tag" "$rc"
  done
done
