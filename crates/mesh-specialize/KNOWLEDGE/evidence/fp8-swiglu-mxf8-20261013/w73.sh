set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w73-swiglu-defaults-20261013; mkdir -p $T/pre $T/mtp4 $T/short
cp "$0" $T/w73.sh
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
ptxas -arch=sm_120a -v $S/probes.ptx -o /dev/null > $T/ptxas.log 2>&1; echo "ptxas $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
sha256sum $XTASK $PTX > $T/build-hashes.txt
cp $S/w71-fp8large-20261013/pre/tok-*.json $T/pre/; sha256sum $T/pre/tok-*.json > $T/pre/input-hashes.txt
bash -s > $T/run.log 2>&1 <<INNER
set -u
for v in \$(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "\$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
chunk() { local n=\$1 p=\$2 out=\$3 reps=\$4; shift 4
  env "\$@" CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 1800 "$XTASK" specialize qwen-chunked-bench --artifact "$MODEL" --tokens-file "$T/pre/tok-\$p.json" \
    --chunk-size 2048 --output-tokens \$out --repetitions \$reps --ptx "$PTX" --device 0 --output "$T/pre/\$n-\$p.json" > "$T/pre/\$n-\$p.log" 2>&1
  echo "pre \$n \$p exit=\$?" >> "$T/exits.txt"; }
bench() { local dir=\$1 n=\$2 p=\$3 out=\$4 reps=\$5; shift 5
  env "\$@" CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 900 "$XTASK" specialize qwen-model-bench --artifact "$MODEL" --tokens "\$(cat $W/tokens-\$p.txt)" \
    --output-tokens \$out --repetitions \$reps --ptx "$PTX" --device 0 --output "$T/\$dir/\$n-\$p.json" > "$T/\$dir/\$n-\$p.log" 2>&1
  echo "\$dir \$n \$p exit=\$?" >> "$T/exits.txt"; }
M=MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8; L=MESH_SPECIALIZE_FP8_SWIGLU_MMA=legacy
for p in wiki-2k pg19-8k; do
  chunk leg \$p 32 2 \$L; chunk mx \$p 32 2 \$M; chunk mx2 \$p 32 2 \$M; chunk leg2 \$p 32 2 \$L
done
chunk mx wiki-32k 8 1 \$M; chunk leg wiki-32k 8 1 \$L
R512=MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS=512; R1024=MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS=1024
bench short t1024 pg19-512 32 2 \$R1024; bench short t512 pg19-512 32 2 \$R512; bench short t512b pg19-512 32 2 \$R512; bench short t1024b pg19-512 32 2 \$R1024
for p in pg19-512 wiki-2k pg19-8k; do bench mtp4 def \$p 256 1 MESH_SPECIALIZE_SPECULATION=mtp4; done
INNER
echo "run $?" >> $T/steps
grep -c 'exit=0' $T/exits.txt >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
