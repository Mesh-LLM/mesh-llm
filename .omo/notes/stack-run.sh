#!/usr/bin/env bash
# Stacked confirmation: default stack at 60197e8029 (start of today's promotions) vs 577b99011e-equivalent
# (helper-pattn-auto-gates), MTP4 pg19-8k, 256 outputs, capacity 40960, all selectors unset, 7 alternating pairs per KV.
set -uo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock; flock 9
OUT=${EVIDENCE_ROOT:?}; [[ $OUT == /* ]]; mkdir "$OUT" || exit 2
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OLD=$RT/helper-dead-head; NEW=$RT/helper-pattn-auto-gates
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer; TOK=$RT/inputs/pg19-8k.txt
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"; mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for b in "$OLD" "$NEW"; do (cd "$b" && sha256sum -c --quiet SHA256SUMS) || exit 3; echo "$b $(cat $b/SOURCE_REVISION)" >> "$OUT/bundles.txt"; done
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
for kv in bf16 fp8; do export MESH_SPECIALIZE_KV_DTYPE=$kv
for pair in 0 1 2 3 4 5 6; do order=(old new); (( pair % 2 )) && order=(new old)
for arm in "${order[@]}"; do B=$OLD; [[ $arm == new ]] && B=$NEW; n=$kv-$pair-$arm
  timeout --kill-after=15s 1800 "$B/xtask" specialize qwen-model-bench --artifact "$ART" --tokens "@$TOK" --output-tokens 256 --repetitions 1 --ptx "$B/probes.ptx" --device 0 --output "$OUT/$n.json" --capacity 40960 > "$OUT/$n.log" 2>&1
  jq -c --arg n "$n" --arg kv "$kv" --arg arm "$arm" --argjson pair $pair '.repetitions[0] as $r | $r.speculation as $s | {n:$n,kv:$kv,arm:$arm,pair:$pair,completed,rounds:$s.rounds,accepted:$s.accepted,prefill_ms:($r.prefill_seconds*1000),decode_ms_per_round:($r.decode_total_seconds*1000/$s.rounds),tok_s:(256/$r.decode_total_seconds),ids:$r.generated_token_ids}' "$OUT/$n.json" > "$OUT/$n-summary.json" && echo "STACK_PASS $n" || echo "STACK_FAIL $n"
done; done; done
python3 - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json,glob,statistics as st,sys
o=sys.argv[1]; R={}
for f in glob.glob(o+'/*-summary.json'):
    r=json.load(open(f)); R[(r['kv'],r['pair'],r['arm'])]=r
for kv in ('bf16','fp8'):
    w=[R[(kv,p,'new')]['decode_ms_per_round']/R[(kv,p,'old')]['decode_ms_per_round'] for p in range(7) if (kv,p,'new') in R and (kv,p,'old') in R]
    pw=[R[(kv,p,'new')]['prefill_ms']/R[(kv,p,'old')]['prefill_ms'] for p in range(7) if (kv,p,'new') in R and (kv,p,'old') in R]
    ids=[R[(kv,p,'new')]['ids']==R[(kv,p,'old')]['ids'] for p in range(7) if (kv,p,'new') in R and (kv,p,'old') in R]
    med=lambda a,k: round(st.median(R[(kv,p,a)][k] for p in range(7) if (kv,p,a) in R),3)
    print(json.dumps({'kv':kv,'pairs':len(w),'decode_ms_old':med('old','decode_ms_per_round'),'decode_ms_new':med('new','decode_ms_per_round'),'decode_ratio_med':round(st.median(w),4),'tok_s_old':med('old','tok_s'),'tok_s_new':med('new','tok_s'),'prefill_ms_old':med('old','prefill_ms'),'prefill_ms_new':med('new','prefill_ms'),'prefill_ratio_med':round(st.median(pw),4),'ids_identical':ids}))
PY
echo STACK_DONE
