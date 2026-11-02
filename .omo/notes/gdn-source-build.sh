#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
exec 8>/tmp/mesh-specialize-build.lock
flock -w 86400 8
TOOLCHAIN="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu"
export PATH="$TOOLCHAIN/bin:$HOME/.cargo/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
for REV in 1e9a90fd20236d43477fff35a6577a309d1d7da4 61d5e2a4f1ccfaf3b978976c4f7cc55b186fc096; do
    SHORT=${REV:0:10}
    TREE="$ROOT/gdn-source-$SHORT"
    OUT="$ROOT/final-bundle-$SHORT"
    test ! -e "$OUT/SHA256SUMS"
    if [[ ! -d "$TREE" ]]; then
        mkdir "$TREE" "$OUT"
        tar xf "$ROOT/final-tree-$SHORT.tar" -C "$TREE"
    fi
    export TMPDIR="$ROOT/tmp" CARGO_TARGET_DIR="$ROOT/tmp/gdn-target-$SHORT"
    (
        cd "$TREE"
        if [[ ! -x "$CARGO_TARGET_DIR/release/xtask" ]]; then
            just specialize-tools-build > "$OUT/build.log" 2>&1
        fi
        RUSTC="$TOOLCHAIN/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' \
            just with-lld "$TOOLCHAIN/bin/cargo" build \
            --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
            --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
            --target-dir target/specialize/nvptx > "$OUT/ptx.log" 2>&1
        cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
        cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
        perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g; s/(\.entry nvfp4_a4_swiglu_prefill_t128ldm_r128_w16\([^)]*\))/$1\n.maxntid 512, 1, 1\n.maxnreg 128/g' "$OUT/probes.ptx"
    )
    printf '%s\n' "$REV" > "$OUT/SOURCE_REVISION"
    (cd "$OUT"; sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS; sha256sum -c SHA256SUMS)
    printf 'GDN_BUILD_OK %s\n' "$SHORT"
done
