set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w68-draftkv-20261013; mkdir -p $T/l32k
cp "$0" $T/w68.sh
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
sha256sum $XTASK $PTX > $T/build-hashes.txt
K=MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=on
ORDER="def= kv=$K kv2=$K def2=" SPEC=mtp4 OUT=256 PROMPTS="pg19-512 wiki-2k pg19-8k" T=$T/mtp4 \
  bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
cp $S/w64-run-20261013/l32k/wiki-32k.txt $T/l32k/; sha256sum $T/l32k/wiki-32k.txt > $T/l32k/input-hash.txt
bash -s > $T/l32k/run.log 2>&1 <<'INNER'
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w68-draftkv-20261013/l32k
W=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
XTASK=$R/target/release/xtask; PTX=$S/probes.ptx; MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "$v"; done
source "$W/gpu-exclusive.sh"; gpu_exclusive_begin
run() { local n=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  env ${envs[@]+"${envs[@]}"} MESH_SPECIALIZE_SPECULATION=mtp4 CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout --kill-after=30s 1800 "$XTASK" specialize qwen-model-bench --artifact "$MODEL" --tokens "@$T/wiki-32k.txt" \
    --output-tokens 256 --repetitions 1 --ptx "$PTX" --device 0 --output "$T/$n.json" > "$T/$n.log" 2>&1
  echo "$n exit=$?" >> "$T/exits.txt"; }
run kv-32k MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=on --
run def-32k --
INNER
echo "l32k $?" >> $T/steps
grep -c 'exit=0' $T/mtp4.log $T/l32k/exits.txt >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
