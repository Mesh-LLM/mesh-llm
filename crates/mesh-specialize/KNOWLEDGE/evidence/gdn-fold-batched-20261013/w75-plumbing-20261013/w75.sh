set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w75-plumbing-20261013; mkdir -p $T/base $T/mtp4 $T/dec
cp "$0" $T/w75.sh
cp $R/target/release/xtask $T/base/xtask; cp $S/probes.ptx $T/base/probes.ptx; sha256sum $T/base/* > $T/base/hashes.txt
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
ptxas -arch=sm_120a -v $S/probes.ptx -o /dev/null > $T/ptxas.log 2>&1; echo "ptxas $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
NX=$R/target/release/xtask; NP=$S/probes.ptx; BX=$T/base/xtask; BP=$T/base/probes.ptx
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer; W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
sha256sum $NX $NP > $T/build-hashes.txt
bash -s > $T/run.log 2>&1 <<INNER
set -u
for v in \$(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "\$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
bench() { local dir=\$1 n=\$2 x=\$3 ptx=\$4 p=\$5 out=\$6; shift 6
  env "\$@" CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 900 "\$x" specialize qwen-model-bench --artifact "$MODEL" --tokens "\$(cat $W/tokens-\$p.txt)" \
    --output-tokens \$out --repetitions 1 --ptx "\$ptx" --device 0 --output "$T/\$dir/\$n-\$p.json" > "$T/\$dir/\$n-\$p.log" 2>&1
  echo "\$dir \$n \$p exit=\$?" >> "$T/exits.txt"; }
M=MESH_SPECIALIZE_SPECULATION=mtp4
for p in pg19-512 wiki-2k pg19-8k; do
  bench mtp4 base $BX $BP \$p 256 \$M
  bench mtp4 new $NX $NP \$p 256 \$M
  bench mtp4 fold $NX $NP \$p 256 \$M MESH_SPECIALIZE_GDN_FOLD=batched
  bench mtp4 fold2 $NX $NP \$p 256 \$M MESH_SPECIALIZE_GDN_FOLD=batched
  bench mtp4 new2 $NX $NP \$p 256 \$M
  bench mtp4 base2 $BX $BP \$p 256 \$M
done
for p in pg19-512 story-128; do
  bench dec base $BX $BP \$p 256 MESH_SPECIALIZE_SPECULATION=off
  bench dec new $NX $NP \$p 256 MESH_SPECIALIZE_SPECULATION=off
  bench dec new2 $NX $NP \$p 256 MESH_SPECIALIZE_SPECULATION=off
  bench dec base2 $BX $BP \$p 256 MESH_SPECIALIZE_SPECULATION=off
done
INNER
echo "run $?" >> $T/steps
grep -c 'exit=0' $T/exits.txt >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
