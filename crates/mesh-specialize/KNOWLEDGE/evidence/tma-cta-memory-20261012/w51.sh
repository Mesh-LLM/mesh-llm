set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize; T=$S/w51-ctatma-20261012; mkdir -p $T
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo PATH=$S2/q8-rust-cargo/bin:$PATH
cd $R
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
rm -f /tmp/w51-mem.txt
ORDER="cta=MESH_SPECIALIZE_LAUNCH_MEM_TRACE=/tmp/w51-mem.txt,MESH_SPECIALIZE_DECODE_GRAPH=off,MESH_SPECIALIZE_VERIFY_GRAPH=off def=" SPEC=off OUT=16 PROMPTS=pg19-512 T=$T/off bash /tmp/spec.sh > $T/off.log 2>&1; echo "off $?" >> $T/steps
ARMS="def=" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1; echo "prefill $?" >> $T/steps
cp /tmp/w51-mem.txt $T/ 2>/dev/null
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
