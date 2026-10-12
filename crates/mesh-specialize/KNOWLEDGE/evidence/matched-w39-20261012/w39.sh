set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w39-matched-20261012
mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
REPS=7 CONFIGS="mtp0-bf16 mtp4-bf16 fastest" INPUTS="story-128:106 pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767" bash crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/run-matched.sh $T/run > $T/run.log 2>&1; echo "run $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
