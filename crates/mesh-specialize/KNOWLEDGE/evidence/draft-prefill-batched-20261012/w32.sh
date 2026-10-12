set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w32-dhead-20261012; mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
ORDER="before=" OUT=256 PROMPTS="pg19-512 story-128 wiki-2k" T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4-before.log 2>&1; echo "before $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ORDER="after= bat=MESH_SPECIALIZE_MTP_DRAFT_PREFILL=batched" OUT=256 PROMPTS="pg19-512 story-128 wiki-2k" T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4-after.log 2>&1; echo "after $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
