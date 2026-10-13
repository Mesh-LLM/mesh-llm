set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w71-fp8large-20261013; mkdir -p $T/pre
cp "$0" $T/w71.sh
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
ptxas -arch=sm_120a -v $S/probes.ptx -o /dev/null > $T/ptxas.log 2>&1; echo "ptxas $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
sha256sum $XTASK $PTX > $T/build-hashes.txt
cp $S/w64-gap-20261013/tok-wiki-2k.json $S/w64-gap-20261013/tok-pg19-8k.json $T/pre/
cp $S/w64-run-20261013/l32k/wiki-32k.json $T/pre/tok-wiki-32k.json
sha256sum $T/pre/tok-*.json > $T/pre/input-hashes.txt
bash -s > $T/pre/run.log 2>&1 <<'INNER'
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w71-fp8large-20261013/pre
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
run() { local n=$1 p=$2 out=$3 reps=$4; shift 4; local envs=("$@")
  env ${envs[@]+"${envs[@]}"} CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 1800 "$XTASK" specialize qwen-chunked-bench --artifact "$MODEL" --tokens-file "$T/tok-$p.json" \
    --chunk-size 2048 --output-tokens $out --repetitions $reps --ptx "$PTX" --device 0 --output "$T/$n-$p.json" > "$T/$n-$p.log" 2>&1
  echo "$n $p exit=$?" >> "$T/exits.txt"; }
L=MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256
for p in wiki-2k pg19-8k; do
  run def $p 32 2; run large $p 32 2 $L; run large2 $p 32 2 $L; run def2 $p 32 2
done
run large wiki-32k 8 1 $L; run def wiki-32k 8 1
INNER
echo "pre $?" >> $T/steps
CASES='mtp4-pg19' TOOLS='memcheck' SWITCHES='default bisect:MTP_DRAFT_PREFILL_KV=off,MTP_TEACHER_ROWS=serial' \
  bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w71-san-mtp-20261013 > $T/san-mtp.log 2>&1
echo "san-mtp $?" >> $T/steps
CASES='chunk-wiki2k' TOOLS='memcheck synccheck racecheck' SWITCHES='large:FP8_PREFILL_LARGE=t128r256' \
  REGEX='fp8_a8_prefill_tma_mxf8_t128r256' RACE_COUNT=4 \
  bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w71-san-large-20261013 > $T/san-large.log 2>&1
echo "san-large $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
