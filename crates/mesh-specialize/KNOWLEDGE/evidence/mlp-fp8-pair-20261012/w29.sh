set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w29-mlppair-20261012
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
mkdir -p $T; cd $R
run() { n=$1; ARMS="$n=" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill-$n.log 2>&1; echo "prefill-$n $?" >> $T/steps
 ORDER="$n=" SPEC=off OUT=256 T=$T/decode bash /tmp/spec.sh >> $T/decode.log 2>&1; echo "decode-$n $?" >> $T/steps
 ORDER="$n=" OUT=256 T=$T/mtp4 bash /tmp/spec.sh >> $T/mtp4.log 2>&1; echo "mtp4-$n $?" >> $T/steps
 (cd $S && ORDER=d2048 bash chunk-bench-w2.sh w29-chunk-$n-20261012 > $T/chunk-$n.log 2>&1); echo "chunk-$n $?" >> $T/steps; }
run before
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
run after
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
