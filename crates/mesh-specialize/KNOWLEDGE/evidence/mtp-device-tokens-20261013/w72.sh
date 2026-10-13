set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w72-devtok-20261013; mkdir -p $T/mtp4
cp "$0" $T/w72.sh
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
XTASK=$S/w72-devtok-build-20261013/bin/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
sha256sum $XTASK $PTX > $T/build-hashes.txt
bash -s > $T/run.log 2>&1 <<INNER
set -u
for v in \$(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "\$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
run() { local n=\$1 p=\$2; shift 2
  env "\$@" MESH_SPECIALIZE_SPECULATION=mtp4 CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 900 "$XTASK" specialize qwen-model-bench --artifact "$MODEL" --tokens "\$(cat $W/tokens-\$p.txt)" \
    --output-tokens 256 --repetitions 1 --ptx "$PTX" --device 0 --output "$T/mtp4/\$n-\$p.json" > "$T/mtp4/\$n-\$p.log" 2>&1
  echo "\$n \$p exit=\$?" >> "$T/exits.txt"; }
for arm in def dt dt2 def2; do
  case \$arm in dt*) E=MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on;; *) E=MESH_SPECIALIZE_MTP_DEVICE_TOKENS=off;; esac
  for p in pg19-512 wiki-2k pg19-8k; do run \$arm \$p \$E; done
done
INNER
echo "mtp4 $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
