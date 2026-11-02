#!/usr/bin/env bash
# CPU gates for split-streamfwd.patch (HEAD 10b58ef823). No GPU work.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$RT/helper-zsplit-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-zsplit
rm -rf "$OUT"; mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
echo "lock acquired $(date -Is)" > "$OUT/status.log"
rc=0
run() { local name=$1; shift; "$@" > "$OUT/$name.log" 2>&1; local r=$?; echo "$name rc=$r" | tee -a "$OUT/status.log"; [ $r -eq 0 ] || rc=1; }
for t in zsplit zsplit-devprop; do
  cd "$RT/helper-$t" || exit 2
  run "$t-fmt" just with-lld cargo fmt --all --check
  run "$t-test" just with-lld cargo test -p mesh-specialize --lib
  run "$t-clippy" just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
done
for t in zsplit-head zsplit; do
  cd "$RT/helper-$t" || exit 2
  run "$t-ptx" env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' \
      "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
      --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$RT/tmp/target-zsplit-nvptx-$t"
  cp "$RT/tmp/target-zsplit-nvptx-$t/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/$t.ptx"
done
(cd "$OUT" && sha256sum zsplit-head.ptx zsplit.ptx > ptx.sha256 && cmp zsplit-head.ptx zsplit.ptx && echo "PTX identical" >> ptx.sha256) || rc=1
echo "ZSPLIT_GATES rc=$rc $(date -Is)" | tee -a "$OUT/status.log"
exit $rc
