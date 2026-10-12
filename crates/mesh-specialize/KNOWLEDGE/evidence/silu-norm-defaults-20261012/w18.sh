set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w18-silu-20261012; mkdir -p $T
while [ ! -f $S/w17-long-20261012/done ]; do sleep 60; done
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ORDER="rep= ns=MESH_SPECIALIZE_DECODE_SILU=ninfer rep2= ns2=MESH_SPECIALIZE_DECODE_SILU=ninfer" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1; echo "decode $?" >> $T/steps
ORDER="pool=MESH_SPECIALIZE_DEVICE_POOL=on ns=MESH_SPECIALIZE_DEVICE_POOL=on,MESH_SPECIALIZE_DECODE_SILU=ninfer" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
ORDER="sd sv sdrep svrep" bash /tmp/score-w18.sh score-w18-20261012 > $T/score.log 2>&1; echo "score $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
