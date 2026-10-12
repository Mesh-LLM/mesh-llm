set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w35-splits-20261012
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
mkdir -p $T; cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
ORDER="def= c340=MESH_SPECIALIZE_VERIFY_ATTENTION_MAX_SPLITS=340 c512=MESH_SPECIALIZE_VERIFY_ATTENTION_MAX_SPLITS=512" PROMPTS="pg19-512 wiki-2k pg19-8k" OUT=256 T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
