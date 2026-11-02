#!/usr/bin/env bash
# CPU-only gates for dead-step5-on-fiverow.patch on the tmpfiverow base (521f9ecbb8).
# Builds sm_120a PTX on base and base+step5, then runs fmt/test/clippy on base+step5.
# No CUDA context, no GPU lock. Cargo serialised by /tmp/mesh-specialize-build.lock.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
D=$RT/helper-d5f
OUT=$D/gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-d5f
export CUDA_VISIBLE_DEVICES=''
rm -rf "$OUT" && mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf 'D5F_GATE_PASS %s\n' "$name" | tee -a "$OUT/status.log"
    else
        local status=$?
        printf 'D5F_GATE_FAIL %s exit=%s\n' "$name" "$status" | tee -a "$OUT/status.log"
        return "$status"
    fi
}
ptx() {
    local tag=$1
    run "ptx-$tag" env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
        "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx-$tag"
    cp "$CARGO_TARGET_DIR/nvptx-$tag/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes-$tag.ptx"
    grep -oE '^\.visible \.entry [A-Za-z0-9_]+' "$OUT/probes-$tag.ptx" | awk '{print $3}' | sort > "$OUT/entries-$tag.txt"
}
for tag in base step5; do
    rm -rf "$D/tree-$tag" && mkdir -p "$D/tree-$tag"
    tar -xzf "$D/base-521f9ecbb8.tar.gz" -C "$D/tree-$tag"
done
cd "$D/tree-step5"
git apply --whitespace=nowarn "$D/dead-step5-on-fiverow.patch"
sha256sum "$D/dead-step5-on-fiverow.patch" > "$OUT/patch.sha256"
(cd "$D/tree-base" && ptx base)
ptx step5
run fmt cargo fmt --all --check
run test-mesh-specialize just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
grep -h -E '^test result:' "$OUT"/test-*.log > "$OUT/test-results.txt"
diff "$OUT/entries-base.txt" "$OUT/entries-step5.txt" > "$OUT/entry-diff.txt" || true
python3 "$D/ptx-func-compare.py" "$OUT/probes-base.ptx" "$OUT/probes-step5.ptx" > "$OUT/func-compare.txt"
printf 'D5F_GATES_DONE base=%s step5=%s\n' "$(wc -l < "$OUT/entries-base.txt")" "$(wc -l < "$OUT/entries-step5.txt")" | tee -a "$OUT/status.log"
