set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w12-vfg-20261011
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
while [ ! -e /tmp/w11.done ]; do sleep 30; done
mkdir -p $T; cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
bash /tmp/ctest.sh > $T/ctest.log 2>&1; echo "ctest $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ORDER="pool=MESH_SPECIALIZE_DEVICE_POOL=on vfg=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_VERIFY_FUSED_GDN=on vfg8=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_VERIFY_FUSED_GDN=on,MESH_SPECIALIZE_KV_DTYPE=fp8" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
