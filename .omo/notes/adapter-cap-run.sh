#!/usr/bin/env bash
# GPU0 A/B for the NInfer parity adapter Context capacity: old automatic (fill-the-card) adapter
# vs new explicit-minimum-for-max_context adapter. BF16 MTP4, 8192 input, 256 outputs,
# --max-context 40960. Peak = NVML per-process used memory, max over ~10 ms samples, the same
# query as tools/xtask/src/specialize/parity_contract/peak_memory.rs and inputs/peakmem.sh.
# The new adapter forks a short-lived automatic probe child before its measured engine; the
# child PID is recorded in the report (context_capacity.probe_process_id) and sampled
# separately, so the main-PID peak is the measured engine only.
set -uo pipefail
: "${EVIDENCE_ROOT:?EVIDENCE_ROOT is required}"
R=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$EVIDENCE_ROOT/adapter-cap-ab
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/lib:/opt/cuda/targets/x86_64-linux/lib
export TMPDIR="$R/tmp/adapter-cap" XDG_CACHE_HOME="$R/tmp/adapter-cap/cache" CUDA_CACHE_PATH="$R/tmp/adapter-cap/cuda"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock 9
[[ $(docker ps --format '{{.Names}}' | grep -c comfyui-mcp) == 0 ]] || { echo "comfyui-mcp running" >&2; exit 2; }
OLD=$R/ninfer-adapter-20261026/ninfer_parity_adapter
NEW=$R/helper-adapter-cap/ninfer_parity_adapter
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOK=/data/parity4-evidence-20261025/ninfer-mtp4-8192-frozen-prompt/tokens8192.u32
sha256sum "$OLD" "$NEW" "$TOK" "$0" > "$OUT/inputs.sha256"
for k in ${!MESH_SPECIALIZE_@}; do unset "$k"; done

# All compute-app rows on GPU0 each tick: "<ns> <pid> <MiB>". Lets us split main vs probe PID.
sample() { # $1=pid $2=file
  while kill -0 "$1" 2>/dev/null; do
    t=$(date +%s%N)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i 0 |
      awk -F', ' -v t="$t" '{print t, $1, $2}' >> "$2"
    sleep 0.01
  done
}
peak() { awk -v p="$2" '$2==p{if($3>m)m=$3}END{print m+0}' "$1"; } # MiB

rc_all=0
for arm in old new; do
  [[ $arm == old ]] && A=$OLD || A=$NEW
  "$A" --artifact "$ART" --tokens "$TOK" --device 0 --max-context 40960 --prefill-chunk 2048 \
    --kv bf16 --speculation 4 --proposal-head optimized --output-tokens 256 --warmup-output-tokens 6 \
    --temperature 0 --seed 1 --allow-prefix-reuse false --stop none --warmup 1 --repetitions 1 \
    --output "$OUT/$arm.json" > "$OUT/$arm.log" 2>&1 &
  pid=$!; echo "$pid" > "$OUT/$arm.pid"; : > "$OUT/$arm.samples"
  sample "$pid" "$OUT/$arm.samples"; wait "$pid"; rc=$?; [[ $rc == 0 ]] || rc_all=1
  main=$(peak "$OUT/$arm.samples" "$pid")
  probe_pid=$(jq -r '.context_capacity.probe_process_id // empty' "$OUT/$arm.json" 2>/dev/null)
  probe=$([[ -n $probe_pid ]] && peak "$OUT/$arm.samples" "$probe_pid" || echo none)
  echo "ADAPTER_CAP $arm rc=$rc pid=$pid main_peak_mib=$main probe_pid=${probe_pid:-none} probe_peak_mib=$probe" | tee -a "$OUT/summary.txt"
done

# Identity and speed comparison.
python3 - "$OUT" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
out = sys.argv[1]
r = {a: json.load(open(f"{out}/{a}.json")) for a in ("old", "new")}
ids = {a: r[a]["repetitions"][0]["generated_token_ids"] for a in r}
for a in r:
    m = r[a]["repetitions"][0]
    t = m["timings"]
    n = len(m["generated_token_ids"])
    print(f"ADAPTER_CAP_SPEED {a} generated={n} prefill_s={t['prefill_seconds']:.4f} "
          f"gen_wall_s={t['generation_wall_seconds']:.4f} decode_tok_s={(n-1)/t['generation_wall_seconds']:.2f} "
          f"rounds={m['speculative']['rounds']} accepted={m['speculative']['accepted_tokens']}")
print("ADAPTER_CAP_CAPACITY new", json.dumps(r["new"].get("context_capacity")))
print("ADAPTER_CAP_IDS_IDENTICAL", ids["old"] == ids["new"], "warmup_identical",
      r["old"]["warmups"][0]["generated_token_ids"] == r["new"]["warmups"][0]["generated_token_ids"])
PY
echo "ADAPTER_CAP_DONE rc=$rc_all" | tee -a "$OUT/summary.txt"
exit $rc_all
