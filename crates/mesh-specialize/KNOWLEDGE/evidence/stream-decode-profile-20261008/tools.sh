#!/bin/bash
set -o pipefail
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
source ~/.zshenv 2>/dev/null; export PATH=$HOME/.cargo/bin:$PATH
just --working-directory $R --justfile $R/Justfile specialize-tools-build 2>&1 | grep -E '^error|^warning|-->|Finished' | head -40
sha256sum $R/target/release/xtask
