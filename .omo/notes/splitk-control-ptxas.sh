#!/usr/bin/env bash
# CPU-only control: PTX + ptxas of plain HEAD (splitk.patch reversed) with the same recipe, to
# attribute ptxas spills that splitk does not touch.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$RT/helper-splitk-gates/control-head
SRC=$RT/tmp/splitk-control-src
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-splitk-control
rm -rf "$SRC" "$OUT"; mkdir -p "$SRC" "$OUT"
(cd "$RT/helper-splitk" && tar -cf - crates/mesh-specialize/kernels/nvptx) | tar -xf - -C "$SRC"
(cd "$SRC" && git apply -R --include='crates/mesh-specialize/kernels/nvptx/*' "$RT/helper-splitk-gates/splitk.patch")
cd "$SRC"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a "$TC/bin/cargo" build \
    --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda \
    -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx" > "$OUT/ptx.log" 2>&1
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
"$RT/helper-splitk-gates/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared" > "$OUT/ptx-export.log" 2>&1
ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin" > "$OUT/ptxas.log" 2>&1
spills() { awk '/Function properties for /{n=$NF} /bytes stack frame/ && ($5!=0 || $9!=0){print n}' "$1" | sort; }
spills "$OUT/ptxas.log" > "$OUT/spills-head.txt"
spills "$RT/helper-splitk-gates/ptxas.log" > "$OUT/spills-splitk.txt"
diff "$OUT/spills-head.txt" "$OUT/spills-splitk.txt" > "$OUT/spills-diff.txt" && echo "CONTROL_SPILLS_IDENTICAL" || echo "CONTROL_SPILLS_DIFFER"
cat "$OUT/spills-head.txt"
