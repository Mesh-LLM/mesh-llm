#!/usr/bin/env bash
set -Eeuo pipefail
U=/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT
export CARGO_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rust-cargo
export RUSTUP_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rustup
export CARGO_TARGET_DIR=$U/target
export PATH="$CARGO_HOME/bin:/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=
unset MACOSX_DEPLOYMENT_TARGET
finish() { local rc=$?; trap - EXIT; printf '%s\n' "$rc" > "$U/tests/tests.rc"; printf 'EXIT=%s\n' "$rc"; }
trap finish EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock -x 9
for filter in teacher_scoring long_window_chunks_cover_every_scored_position_once; do
  rc=0
  systemd-run --user --scope -p MemoryMax=40G timeout 7200 just --working-directory "$U/src" --justfile "$U/src/Justfile" with-lld cargo test -p mesh-specialize "$filter" > "$U/tests/$filter.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$U/tests/$filter.rc"
  if ((rc)); then exit "$rc"; fi
done
