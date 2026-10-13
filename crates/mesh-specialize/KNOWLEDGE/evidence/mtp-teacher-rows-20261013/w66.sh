set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; T=$S/w66-teacher-20261013; mkdir -p $T
cp "$0" $T/w66.sh
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:/opt/cuda/bin:$PATH
cd $R
just specialize-ptx > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps
just with-lld cargo build --release -p xtask > $T/xtask.log 2>&1; echo "xtask $?" >> $T/steps
sha256sum $R/target/release/xtask $S/probes.ptx > $T/build-hashes.txt
B=MESH_SPECIALIZE_MTP_TEACHER_ROWS=batched
ORDER="ser= bat=$B bat2=$B ser2=" SPEC=mtp4 OUT=256 PROMPTS="pg19-512 wiki-2k pg19-8k" T=$T/mtp4 \
  bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
grep -c 'exit=0' $T/mtp4.log >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt
curl -s -o /dev/null -w '%{http_code}\n' --max-time 5 http://127.0.0.1:1235/health >> $T/service.txt
touch $T/done
