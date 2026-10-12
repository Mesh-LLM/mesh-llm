set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w53-recta-20261012
while [ ! -e $S/w52-matched-20261012/done ]; do sleep 60; done
mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
ARMS="def= s4=MESH_SPECIALIZE_FP8_PREFILL_STAGES=4,MESH_SPECIALIZE_FP8_PREFILL_PAIR=off s3np=MESH_SPECIALIZE_FP8_PREFILL_PAIR=off stma=MESH_SPECIALIZE_FP8_SWIGLU_TMA=on" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; echo "prefill $?" >> $T/steps
cd $S; ORDER="d2048 stma" bash chunk-bench-w2.sh w53-chunk-20261012 > $T/chunk.log 2>&1; echo "chunk $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
