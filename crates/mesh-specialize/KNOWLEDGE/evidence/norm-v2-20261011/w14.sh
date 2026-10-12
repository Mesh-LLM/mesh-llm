set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w14-normv2-20261011
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R; mkdir -p $T
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
bash /tmp/ctest.sh > $T/ctest.log 2>&1; echo "ctest $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ARMS="leg= v2=MESH_SPECIALIZE_NORM_KERNEL=v2" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; echo "prefill $?" >> $T/steps
ORDER="leg= v2=MESH_SPECIALIZE_NORM_KERNEL=v2 leg2= v22=MESH_SPECIALIZE_NORM_KERNEL=v2" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1; echo "decode $?" >> $T/steps
ORDER="leg=MESH_SPECIALIZE_DEVICE_POOL=on v2=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_NORM_KERNEL=v2" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
grep -q 'env_of\[nv2\]' $S/chunk-bench-w2.sh || sed -i '/env_of\[prof\]/a env_of[nv2]="MESH_SPECIALIZE_NORM_KERNEL=v2"; chunk_of[nv2]=2048' $S/chunk-bench-w2.sh
cd $S; ORDER="d2048 nv2" bash chunk-bench-w2.sh w14-chunk-20261011 > $T/chunk.log 2>&1; echo "chunk $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
