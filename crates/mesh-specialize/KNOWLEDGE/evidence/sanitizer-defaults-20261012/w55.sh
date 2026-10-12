set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w55-san-20261012
mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
CASES="decode-nograph decode-graph mtp4-pg19 mtp4-pg19-nograph prefill-pg19 chunk-wiki2k" bash $R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh w55-sanrun-20261012 > $T/san.log 2>&1; echo "san $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
