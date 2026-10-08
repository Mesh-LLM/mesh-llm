#!/bin/bash
set -e
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
export RUSTUP_HOME=$S2/q8-rustup
export CARGO_HOME=$S2/q8-rust-cargo
export PATH=$S2/q8-rust-cargo/bin:$PATH
just --working-directory $R --justfile $R/Justfile specialize-ptx 2>&1 | grep -E 'error|warning|-->|Finished|^ *[0-9]+ \|' | head -60
P=$R/target/specialize/probes.ptx
sha256sum $P
/opt/cuda/bin/ptxas -arch=sm_120a -v $P -o /dev/null > /tmp/ptxas.out 2>&1 || true
for k in ${KERNELS:-nvfp4_a4_swiglu_prefill nvfp4_a4_prefill}; do
  echo "-- $k"
  grep -A3 "Compiling entry function '$k'" /tmp/ptxas.out | grep -E 'registers|spill|smem' ; done
