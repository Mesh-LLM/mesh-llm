set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w74-staticadd-20261013; mkdir -p $T/dec $T/prof $T/l32k $T/mtp4
cp "$0" $T/w74.sh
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
cp $S/w64-run-20261013/l32k/wiki-32k.txt $T/l32k/
bash -s > $T/run.log 2>&1 <<INNER
set -u
for v in \$(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "\$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
bench() { local dir=\$1 n=\$2 tok=\$3 out=\$4; shift 4
  env "\$@" CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 1200 "$XTASK" specialize qwen-model-bench --artifact "$MODEL" --tokens "\$tok" \
    --output-tokens \$out --repetitions 1 --ptx "$PTX" --device 0 --output "$T/\$dir/\$n.json" > "$T/\$dir/\$n.log" 2>&1
  echo "\$dir \$n exit=\$?" >> "$T/exits.txt"; }
D=MESH_SPECIALIZE_FP8_ADD_DECODE=dynamic; St=MESH_SPECIALIZE_FP8_ADD_DECODE=static
for arm in dyn st st2 dyn2; do
  case \$arm in st*) E=\$St;; *) E=\$D;; esac
  for p in pg19-512 story-128; do bench dec \$arm-\$p "\$(cat $W/tokens-\$p.txt)" 256 \$E; done
done
P=(MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=decode)
bench prof dyn-pg19-512 "\$(cat $W/tokens-pg19-512.txt)" 16 "\${P[@]}" \$D
bench prof st-pg19-512 "\$(cat $W/tokens-pg19-512.txt)" 16 "\${P[@]}" \$St
for arm in mdef mdt mdt2 mdef2; do
  case \$arm in mdt*) E=MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on;; *) E=MESH_SPECIALIZE_MTP_DEVICE_TOKENS=off;; esac
  for p in pg19-512 wiki-2k pg19-8k; do bench mtp4 \$arm-\$p "\$(cat $W/tokens-\$p.txt)" 256 MESH_SPECIALIZE_SPECULATION=mtp4 \$E; done
done
bench l32k st-32k "@$T/l32k/wiki-32k.txt" 64 \$St
bench l32k dyn-32k "@$T/l32k/wiki-32k.txt" 64 \$D
INNER
echo "run $?" >> $T/steps
grep -c 'exit=0' $T/exits.txt >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
