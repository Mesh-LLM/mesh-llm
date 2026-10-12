set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w20-tma-20261012; mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
bash /tmp/ctest.sh > $T/ctest.log 2>&1; echo "ctest $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ARMS="def= stma=MESH_SPECIALIZE_FP8_SWIGLU_TMA=on" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; echo "prefill $?" >> $T/steps
ORDER="def=" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1; echo "decode $?" >> $T/steps
ORDER="pool=MESH_SPECIALIZE_DEVICE_POOL=on" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
ORDER="pool=MESH_SPECIALIZE_DEVICE_POOL=on" PROMPTS="wiki-2k pg19-8k" OUT=256 T=$T/long bash /tmp/spec.sh > $T/long.log 2>&1; echo "long $?" >> $T/steps
cd $S && ORDER="d2048 stma" bash chunk-bench-w2.sh w20-chunk-20261012 > $T/chunk.log 2>&1; echo "chunk $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
