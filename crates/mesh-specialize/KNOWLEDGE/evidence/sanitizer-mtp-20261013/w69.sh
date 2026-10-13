set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w69-prof32k-san-20261013; mkdir -p $T/l32k
cp "$0" $T/w69.sh
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
sha256sum $XTASK $PTX > $T/build-hashes.txt
cp $S/w64-run-20261013/l32k/wiki-32k.json $T/l32k/; sha256sum $T/l32k/wiki-32k.json > $T/l32k/input-hash.txt
bash -s > $T/l32k/run.log 2>&1 <<'INNER'
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w69-prof32k-san-20261013/l32k
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
env MESH_SPECIALIZE_STREAM_PROFILE=prefill CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
  timeout --kill-after=30s 1800 "$XTASK" specialize qwen-chunked-bench --artifact "$MODEL" --tokens-file "$T/wiki-32k.json" \
  --chunk-size 2048 --output-tokens 2 --repetitions 1 --ptx "$PTX" --device 0 --output "$T/chunkprof-32k.json" > "$T/chunkprof-32k.log" 2>&1
echo "chunkprof-32k exit=$?" >> "$T/exits.txt"
INNER
echo "l32k $?" >> $T/steps
CASES='mtp4-pg19 mtp4-pg19-nograph' TOOLS='memcheck synccheck racecheck' \
  REGEX='native_mtp|attention_kv_append|attention_qk_prepare' RACE_COUNT=64 \
  bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w69-san-20261013 > $T/san.log 2>&1
echo "san $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
