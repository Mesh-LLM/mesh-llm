set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w22-pool-20261012; mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:/usr/local/cuda/bin:$PATH
cd $R
st(){ echo "$1 $2" >> $T/steps; }
bash /tmp/ptx.sh > $T/ptx.log 2>&1; st ptx $?
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; st xtask $?
ARMS="def= pool=MESH_SPECIALIZE_DEVICE_POOL=on" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; st prefill $?
ORDER="def= pool=MESH_SPECIALIZE_DEVICE_POOL=on" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh > $T/decode.log 2>&1; st decode $?
(cd $S && ORDER="d2048 pool" bash chunk-bench-w2.sh w22-chunk-20261012) > $T/chunk.log 2>&1; st chunk $?
SWITCHES="pool:DEVICE_POOL=on" bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w22-san-20261012 > $T/san.log 2>&1; st san $?
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
