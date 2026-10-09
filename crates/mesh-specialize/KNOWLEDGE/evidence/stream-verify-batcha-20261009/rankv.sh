#!/bin/bash
# usage: bash /tmp/rankv.sh <trial-dir> [prompt]
T=$1; p=${2:-pg19-512}
for r in rows2 rows5; do
  echo "== $r"
  jq -r ".stream_verify_profile.forwards.$r.kernels | ([.groups[].total_gpu_ms]|add|tostring) + \" ms total, launches \" + ([.groups[].count]|add|tostring)" "$T/prof-$p.json"
  jq -r ".stream_verify_profile.forwards.$r.kernels.groups|sort_by(-.total_gpu_ms)[:16][]|\"\(.total_gpu_ms*1000|round/1000) \(.count) \(.kernel) \(.grid|tostring)\"" "$T/prof-$p.json"
done
