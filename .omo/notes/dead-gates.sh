#!/usr/bin/env bash
# CPU-only gates for the dead-code removal steps. Usage: dead-gates.sh <step 0..6> [bundle-dir]
# Step 0 is unmodified HEAD 60197e8029. Step N extracts the HEAD archive fresh and
# applies patches/dead-step1..N.patch in order. No CUDA context, no GPU lock.
set -euo pipefail
STEP=$1
BUNDLE=${2:-}
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
D=$RT/helper-dead
HEAD_REV=60197e8029c10f9d71aeac62218aca5d8eceef08
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-dead
export CUDA_VISIBLE_DEVICES=''
OUT=$D/gates/step$STEP
rm -rf "$OUT" && mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
rm -rf "$D/tree" && mkdir -p "$D/tree"
tar -xzf "$D/head-$(cut -c1-10 <<<"$HEAD_REV").tar.gz" -C "$D/tree"
cd "$D/tree"
for ((i = 1; i <= STEP; i++)); do
    git apply --whitespace=nowarn "$D/patches/dead-step$i.patch"
    sha256sum "$D/patches/dead-step$i.patch" >> "$OUT/patches.sha256"
done
run() {
    local name=$1
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf 'DEAD_GATE_PASS step=%s %s\n' "$STEP" "$name" | tee -a "$OUT/status.log"
    else
        local status=$?
        printf 'DEAD_GATE_FAIL step=%s %s exit=%s\n' "$STEP" "$name" "$status" | tee -a "$OUT/status.log"
        return "$status"
    fi
}
if [[ $STEP != 0 || -z $BUNDLE ]]; then
    run fmt cargo fmt --all --check
    run test-mesh-specialize just with-lld cargo test -p mesh-specialize --lib
    run test-xtask just with-lld cargo test -p xtask
    run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
fi
# PTX recipe from RT/inputs/headbundle2.sh.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx"
PTX=$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx
cp "$PTX" "$OUT/probes.ptx"
grep -oE '^\.visible \.entry [A-Za-z0-9_]+' "$OUT/probes.ptx" | awk '{print $3}' | sort > "$OUT/entries.txt"
grep -h -E '^test result:' "$OUT"/test-*.log > "$OUT/test-results.txt" 2>/dev/null || true
if [[ -n $BUNDLE ]]; then
    run build-xtask just with-lld cargo build --release -p xtask
    mkdir -p "$BUNDLE"
    cp "$CARGO_TARGET_DIR/release/xtask" "$BUNDLE/xtask"
    cp "$OUT/probes.ptx" "$BUNDLE/probes.ptx"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$BUNDLE/probes.ptx"
    {
        echo "$HEAD_REV"
        [[ -f $OUT/patches.sha256 ]] && sed 's/^/+ /' "$OUT/patches.sha256"
    } > "$BUNDLE/SOURCE_REVISION"
    (cd "$BUNDLE" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
    printf 'DEAD_BUNDLE step=%s %s\n' "$STEP" "$BUNDLE" | tee -a "$OUT/status.log"
fi
printf 'DEAD_GATES_DONE step=%s entries=%s\n' "$STEP" "$(wc -l < "$OUT/entries.txt")" | tee -a "$OUT/status.log"
