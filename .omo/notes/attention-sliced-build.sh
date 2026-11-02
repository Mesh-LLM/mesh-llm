#!/usr/bin/env bash
# Internal qualification bundle. Existing outputs are never reused or removed.
set -euo pipefail
[[ $# == 2 ]] || {
    printf 'usage: bash %s ROOT FULL_REV\n' "$0" >&2
    exit 2
}
ROOT=$(realpath -e "${1:?workspace root}")
REV=${2:?full committed revision}
[[ $REV =~ ^[0-9a-f]{40}$ ]] || {
    printf 'FULL_REV must contain exactly 40 lowercase hexadecimal characters\n' >&2
    exit 2
}
SHORT=${REV:0:10}
ARCHIVE="$ROOT/final-tree-$SHORT.tar"
TREE="$ROOT/attention-source-$SHORT"
OUT="$ROOT/attention-bundle-$SHORT"
TARGET="$ROOT/attention-target-$SHORT"
TOOLCHAIN="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu"
export PATH="$TOOLCHAIN/bin:$HOME/.cargo/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export RUSTC="$TOOLCHAIN/bin/rustc" RUSTC_WRAPPER=
test -s "$ARCHIVE"
test -x "$TOOLCHAIN/bin/rustc"
test -x "$TOOLCHAIN/bin/cargo"
exec 8>/tmp/mesh-specialize-build.lock
flock -x 8
for path in "$TREE" "$OUT" "$TARGET"; do
    [[ ! -e $path && ! -L $path ]] || {
        printf 'refusing existing output: %s\n' "$path" >&2
        exit 1
    }
done
mkdir "$TREE" "$OUT" "$TARGET"
sha256sum "$ARCHIVE" "$0" > "$OUT/build-inputs.sha256"
"$TOOLCHAIN/bin/rustc" --version --verbose > "$OUT/rustc-version.txt"
"$TOOLCHAIN/bin/cargo" --version --verbose > "$OUT/cargo-version.txt"
tar xf "$ARCHIVE" -C "$TREE"
export TMPDIR="$TARGET/tmp" CARGO_TARGET_DIR="$TARGET"
mkdir "$TMPDIR"
(
    cd "$TREE"
    just specialize-tools-build > "$OUT/tools-build.log" 2>&1
    RUSTFLAGS='-Ctarget-cpu=sm_120a' \
        just with-lld "$TOOLCHAIN/bin/cargo" build \
        --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
        --target-dir target/specialize/nvptx > "$OUT/ptx-build.log" 2>&1
    cp "$TARGET/release/xtask" "$OUT/xtask"
    cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx \
        "$OUT/probes.ptx"
    # All three transformations from just/specialize.just, with missing entries fatal.
    perl -0pi -e '
        $a = s/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g;
        $b = s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g;
        $c = s/(\.entry nvfp4_a4_swiglu_prefill_t128ldm_r128_w16\([^)]*\))/$1\n.maxntid 512, 1, 1\n.maxnreg 128/g;
        die "missing launch-bound transformation entry\n" unless $a && $b && $c;
    ' "$OUT/probes.ptx"
    cp crates/mesh-specialize/validation/scripts/compare_scores.py "$OUT/compare_scores.py"
    sha256sum just/specialize.just \
        crates/mesh-specialize/src/kernels/cuda/stream_forward/attention_projections.rs \
        crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_fused_quant.rs \
        > "$OUT/source-inputs.sha256"
)
printf '%s\n' "$REV" > "$OUT/SOURCE_REVISION"
(
    cd "$OUT"
    sha256sum xtask probes.ptx compare_scores.py SOURCE_REVISION \
        source-inputs.sha256 build-inputs.sha256 rustc-version.txt cargo-version.txt \
        tools-build.log ptx-build.log > SHA256SUMS
    sha256sum -c SHA256SUMS
)
printf 'ATTENTION_BUILD_DONE revision=%s tree=%s bundle=%s\n' "$REV" "$TREE" "$OUT"
