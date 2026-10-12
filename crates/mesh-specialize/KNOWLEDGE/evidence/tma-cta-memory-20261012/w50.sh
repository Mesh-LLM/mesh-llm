set -u
S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
T=$S/w50-notma-20261012
mkdir -p $T
rm -f /tmp/w50-mem.txt
ORDER="notma=MESH_SPECIALIZE_LAUNCH_MEM_TRACE=/tmp/w50-mem.txt,MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=cp-async,MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=cp-async,MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=cp-async,MESH_SPECIALIZE_DECODE_GRAPH=off,MESH_SPECIALIZE_VERIFY_GRAPH=off" SPEC=off OUT=16 PROMPTS=pg19-512 T=$T/off bash /tmp/spec.sh > $T/off.log 2>&1
echo "off $?" >> $T/steps
cp /tmp/w50-mem.txt $T/ 2>/dev/null
systemctl --user is-active ninfer-qwen38 > $T/service.txt
touch $T/done
