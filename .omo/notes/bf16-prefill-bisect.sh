#!/usr/bin/env bash
# BF16 prefill bisect on helper-pattn-auto-gates (577b99011e): default vs one selector off, 4 alternating pairs each.
set -uo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock; flock 9
OUT=${EVIDENCE_ROOT:?}; [[ $OUT == /* ]]; mkdir "$OUT" || exit 2
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025; B=$RT/helper-pattn-auto-gates
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer; TOK=$RT/inputs/pg19-8k.txt
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"; mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
(cd "$B" && sha256sum -c --quiet SHA256SUMS) || exit 3
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto MESH_SPECIALIZE_KV_DTYPE=bf16
run() { local n=$1; shift
  env "$@" timeout --kill-after=15s 1800 "$B/xtask" specialize qwen-model-bench --artifact "$ART" --tokens "@$TOK" --output-tokens 256 --repetitions 1 --ptx "$B/probes.ptx" --device 0 --output "$OUT/$n.json" --capacity 40960 > "$OUT/$n.log" 2>&1
  jq -c --arg n "$n" '.repetitions[0] as $r | {n:$n,completed,prefill_ms:($r.prefill_seconds*1000),decode_ms_per_round:($r.decode_total_seconds*1000/$r.speculation.rounds)}' "$OUT/$n.json" | tee -a "$OUT/runs.jsonl"; }
for sel in MESH_SPECIALIZE_MTP_ATTENTION MESH_SPECIALIZE_PDL MESH_SPECIALIZE_DEVICE_PROPOSAL MESH_SPECIALIZE_FIVEROW_PROJ MESH_SPECIALIZE_MTP_OPS; do
  short=${sel#MESH_SPECIALIZE_}
  for p in 0 1 2 3; do
    if (( p % 2 )); then run "$short-$p-off" "$sel=off"; run "$short-$p-def" ; else run "$short-$p-def"; run "$short-$p-off" "$sel=off"; fi
  done
done
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json,sys,statistics as st,collections
R={}
for l in open(sys.argv[1]+'/runs.jsonl'):
    r=json.loads(l); s,p,a=r['n'].rsplit('-',2); R[(s,int(p),a)]=r
for s in sorted({k[0] for k in R}):
    ps=[p for p in range(4) if (s,p,'off') in R and (s,p,'def') in R and R[(s,p,'off')]['completed'] and R[(s,p,'def')]['completed']]
    w=[R[(s,p,'def')]['prefill_ms']/R[(s,p,'off')]['prefill_ms'] for p in ps]
    d=[R[(s,p,'def')]['decode_ms_per_round']/R[(s,p,'off')]['decode_ms_per_round'] for p in ps]
    print(json.dumps({'selector':s,'pairs':len(ps),'prefill_default_over_off_med':round(st.median(w),4) if w else None,'per_pair':[round(x,4) for x in w],'decode_default_over_off_med':round(st.median(d),4) if d else None}))
PY
echo BISECT_DONE
