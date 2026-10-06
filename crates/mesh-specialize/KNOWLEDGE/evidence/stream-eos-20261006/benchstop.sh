set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
D=$R/target/specialize/$1; mkdir -p $D; cd $D
for v in $(env | grep -o ^MESH_SPECIALIZE_[A-Z_]*); do unset $v; done
cp $R/target/release/xtask $D/xtask; cp $R/target/specialize/probes.ptx $D/probes.ptx 2>/dev/null || cp $R/target/specialize/ptx/probes.ptx $D/probes.ptx
sha256sum xtask probes.ptx > hashes.txt
source /home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/gpu-exclusive.sh; gpu_exclusive_begin
for p in eos-short eos-pending; do for stop in eos none; do for d in 1 4; do n=bench-$p-$stop-d$d
 env MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp$d $( [ $stop = eos ] && echo MESH_SPECIALIZE_SPECULATION_STOP=eos ) systemd-run --user --scope -p MemoryMax=32G ./xtask specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens $(cat /tmp/tokens-$p.txt) --output-tokens 16 --repetitions 2 --ptx $D/probes.ptx --device 0 --output $D/$n.json > $D/$n.log 2>&1
 echo $n $? >> exits.txt; done; done; done
date > finished.txt
