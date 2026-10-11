set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w6-fp8mtp-20261011
while [ ! -f $S/score-w5-20261011/finished.txt ]; do sleep 60; done
mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ORDER="bf16=MESH_SPECIALIZE_DEVICE_POOL=on fp8=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_KV_DTYPE=fp8 bf16b=MESH_SPECIALIZE_DEVICE_POOL=on fp8b=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_KV_DTYPE=fp8" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
