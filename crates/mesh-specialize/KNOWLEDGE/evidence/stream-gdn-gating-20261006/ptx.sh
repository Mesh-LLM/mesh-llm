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
for k in gdn_gating_ninfer_partial_split8 gdn_gating_ninfer_partial_split4 gdn_gating_ninfer_finish fp8_a8_prefill_ninfer; do
  /opt/cuda/bin/ptxas -arch=sm_120a -v $P -o /dev/null 2>&1 | grep -A2 "Function properties for $k\b" ; done
/opt/cuda/bin/ptxas -arch=sm_120a -v $P -o /dev/null 2>&1 | grep -B1 -A1 'gdn_gating_ninfer' | grep -E 'registers|spill|Compiling' 
