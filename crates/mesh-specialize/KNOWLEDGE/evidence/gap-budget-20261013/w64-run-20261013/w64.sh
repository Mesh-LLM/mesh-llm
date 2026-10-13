set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w64-run-20261013
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer; XTASK=$R/target/release/xtask; PTX=$S/probes.ptx
mkdir -p $T/l32k; cp "$0" $T/w64.sh
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:/usr/local/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
sha256sum $XTASK $PTX > $T/build-hashes.txt; ptxas -arch=sm_120a -v $PTX -o /dev/null > $T/ptxas.log 2>&1; echo "ptxas $?" >> $T/steps
STAGES=ours PROMPTS="pg19-512 wiki-2k pg19-8k" NSYS=off \
  bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/gap-budget-20261011/collect.sh w64-gap-20261013 > $T/collect.log 2>&1
echo "collect $?" >> $T/steps
# 32K phase attribution (wiki-32k, 32767 tokens, from the w56 matched inputs).
I=$S/w56-matched-20261012/run/inputs
cp $I/wiki-32k.txt $I/wiki-32k.json $T/l32k/; sha256sum $T/l32k/wiki-32k.* > $T/l32k/input-hashes.txt
bash -s > $T/l32k/run.log 2>&1 <<'INNER'
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w64-run-20261013/l32k
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer; XTASK=$R/target/release/xtask; PTX=$S/probes.ptx
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
run() { local n=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  env ${envs[@]+"${envs[@]}"} CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 1800 "$XTASK" specialize "$@" --ptx "$PTX" --device 0 --output "$T/$n.json" > "$T/$n.log" 2>&1
  echo "$n exit=$?" >> "$T/exits.txt"; }
TOK="@$T/wiki-32k.txt"
run mtp4-32k MESH_SPECIALIZE_SPECULATION=mtp4 -- qwen-model-bench --artifact "$MODEL" --tokens "$TOK" --output-tokens 256 --repetitions 1
run timed-32k -- qwen-model-bench --artifact "$MODEL" --tokens "$TOK" --output-tokens 64 --repetitions 1
run prof-verify-32k MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=verify -- qwen-model-bench --artifact "$MODEL" --tokens "$TOK" --output-tokens 16 --repetitions 1
run prof-decode-32k MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=decode -- qwen-model-bench --artifact "$MODEL" --tokens "$TOK" --output-tokens 16 --repetitions 1
run chunkprof-32k MESH_SPECIALIZE_STREAM_PROFILE=prefill -- qwen-chunked-bench --artifact "$MODEL" --tokens-file "$T/wiki-32k.json" --chunk-size 2048 --output-tokens 2 --repetitions 1
INNER
echo "l32k $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
