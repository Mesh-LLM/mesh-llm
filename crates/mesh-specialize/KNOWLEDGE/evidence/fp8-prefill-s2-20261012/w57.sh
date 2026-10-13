set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w57-s2-20261012; mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ARMS="def= s3np=MESH_SPECIALIZE_FP8_PREFILL_PAIR=off s2=MESH_SPECIALIZE_FP8_PREFILL_STAGES=2,MESH_SPECIALIZE_FP8_PREFILL_PAIR=off" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; echo "prefill $?" >> $T/steps
cd $S; ORDER="d2048 s3np s2" bash chunk-bench-w2.sh w57-chunk-20261012 > $T/chunk.log 2>&1; echo "chunk $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
