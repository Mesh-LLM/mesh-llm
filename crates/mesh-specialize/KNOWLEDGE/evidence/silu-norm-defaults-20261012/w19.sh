set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w19-defaults-20261012
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
while [ ! -e $S/w18-silu-20261012/done ]; do sleep 60; done
mkdir -p $T; cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
bash /tmp/ctest.sh > $T/ctest.log 2>&1; echo "ctest $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
P=MESH_SPECIALIZE_DEVICE_POOL=on; N=MESH_SPECIALIZE_DECODE_SILU
ORDER="rep= dec=$N=decode nin=$N=ninfer rep2= dec2=$N=decode nin2=$N=ninfer" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1; echo "decode $?" >> $T/steps
ORDER="pool=$P dec=$P,$N=decode nin=$P,$N=ninfer pool2=$P dec2=$P,$N=decode nin2=$P,$N=ninfer" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
ORDER="pool=$P dec=$P,$N=decode" PROMPTS="wiki-2k pg19-8k" OUT=256 T=$T/long bash /tmp/spec.sh > $T/long.log 2>&1; echo "long $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
