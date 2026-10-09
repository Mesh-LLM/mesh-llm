#!/usr/bin/env bash
# NInfer d44ab584 op-level reference benches at Qwen3.8-27B NVFP4 shapes on GPU0.
# Usage: bash run-ninfer-opbench.sh <trial_dir>
set -uo pipefail
trial_dir=$1
mkdir -p "$trial_dir"
cd "$trial_dir" || exit 2
source /home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/gpu-exclusive.sh
gpu_exclusive_begin
ninfer=/home/ndizazzo/dev/oss/ninfer
b=$ninfer/build/bench
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
git -C "$ninfer" rev-parse HEAD > ninfer-head.txt
export CUDA_VISIBLE_DEVICES=0
run() {
  local name=$1; shift
  echo "== $name: $*" | tee -a exits.txt
  timeout 900 "$@" > "$name.log" 2>&1
  echo "$name exit=$?" >> exits.txt
}
T=1,2,4,5,8,16,106,128,512,2048
run swiglu-a4 "$b/ninfer_nvfp4_linear_swiglu_bench" --policy a4 --t-sweep $T --warmup 10 --repeat 50 --csv-out swiglu-a4.csv
run swiglu-a16 "$b/ninfer_nvfp4_linear_swiglu_bench" --policy a16 --t-sweep 1,2,4,5,8 --warmup 20 --repeat 200 --csv-out swiglu-a16.csv
run add-a4-k17408 "$b/ninfer_nvfp4_linear_add_bench" --n 5120 --k 17408 --policy a4 --t-sweep $T --warmup 10 --repeat 50 --csv-out add-a4-k17408.csv
run add-a16-k17408 "$b/ninfer_nvfp4_linear_add_bench" --n 5120 --k 17408 --policy a16 --t-sweep 1,2,4,5,8 --warmup 20 --repeat 200 --csv-out add-a16-k17408.csv
run fp8add-a16-k6144 "$b/ninfer_fp8_linear_add_bench" --k 6144 --policy a16 --t-sweep 1,2,4,5,8 --warmup 20 --repeat 200 --csv-out fp8add-a16-k6144.csv
run fp8add-a8-k6144 "$b/ninfer_fp8_linear_add_bench" --k 6144 --policy a8 --t-sweep $T --warmup 10 --repeat 50 --csv-out fp8add-a8-k6144.csv
run gdn-input-fp8-a16 "$b/ninfer_gdn_input_proj_bench" --format fp8 --fp8-policy a16 --tokens 1,2,4,5,8 --cache warm --execution graph --warmup 20 --repeat 200 --csv-out gdn-input-fp8-a16.csv
run gdn-input-fp8-a8 "$b/ninfer_gdn_input_proj_bench" --format fp8 --fp8-policy a8 --tokens 106,128,512,2048 --cache warm --execution graph --warmup 10 --repeat 50 --csv-out gdn-input-fp8-a8.csv
run attn-input-fp8-a16 "$b/ninfer_attn_input_proj_bench" --format fp8 --fp8-policy a16 --tokens 1,2,4,5,8 --cache warm --execution graph --warmup 20 --repeat 200 --csv-out attn-input-fp8-a16.csv
run attn-input-fp8-a8 "$b/ninfer_attn_input_proj_bench" --format fp8 --fp8-policy a8 --tokens 106,128,512,2048 --cache warm --execution graph --warmup 10 --repeat 50 --csv-out attn-input-fp8-a8.csv
run gdn-gating-proj "$b/ninfer_gdn_gating_proj_bench" --geometry 27b --weights parent --op norm --tokens 1,2,4,5,8,16 --execution both --cache warm --warmup 20 --repeat 200 --csv-out gdn-gating-proj.csv
run linear-topk "$b/ninfer_linear_topk_bench" --profile all --warmup 20 --repeat 200
run rmsnorm "$b/ninfer_rmsnorm_bench"
run mtp-round-d4 "$b/ninfer_qwen3_5_mtp_round_bench" --artifact "$model" --device 0 --warmup 5 --reps 50 --draft-tokens 4
run mtp-round-d4-eager "$b/ninfer_qwen3_5_mtp_round_bench" --artifact "$model" --device 0 --warmup 3 --reps 20 --draft-tokens 4 --no-cuda-graph
date --iso-8601=seconds > finished.txt
