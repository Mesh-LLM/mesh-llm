T=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/w2-ab-20261011; mkdir -p $T
ARMS="base= ldm=MESH_SPECIALIZE_NVFP4_TMA_LDM=on ldms=MESH_SPECIALIZE_NVFP4_TMA_LDM=split mxf8=MESH_SPECIALIZE_FP8_MMA=mxf8f6f4" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1
ORDER="base= fp8=MESH_SPECIALIZE_KV_DTYPE=fp8 fp8off=MESH_SPECIALIZE_KV_DTYPE=fp8,MESH_SPECIALIZE_KV_FP8_DIRECT=off grms=MESH_SPECIALIZE_GATED_RMSNORM=on" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1
ORDER="pool=MESH_SPECIALIZE_DEVICE_POOL=on fused=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_GDN_FUSED_RECORD=on batched=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_MTP_DRAFT_PREFILL=batched fp8=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_KV_DTYPE=fp8" SPEC=mtp4 OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1
ORDER="d2048 ldm ldms mxf8 headrun" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/chunk-bench-w2.sh w2-chunk-20261011 > $T/chunk.log 2>&1
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
