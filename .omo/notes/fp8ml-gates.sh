#!/usr/bin/env bash
# CPU-only gates for the producer-warp FP8 128x256 mainloop (MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP).
# Never initializes CUDA or takes the GPU lock. Source: RT/helper-fp8ml = fresh `git archive`
# of HEAD 2094d80696 (RT/tmp/fp8ml-head.tar.gz) + RT/tmp/fp8ml.patch. Outputs RT/helper-fp8ml-gates.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-fp8ml
OUT=$RT/helper-fp8ml-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-fp8ml
rm -rf "$SRC" "$OUT"
mkdir -p "$SRC" "$OUT"
tar -xzf "$RT/tmp/fp8ml-head.tar.gz" -C "$SRC"
(cd "$SRC" && patch -p1 --no-backup-if-mismatch < "$RT/tmp/fp8ml.patch") > "$OUT/apply.log"
cp "$RT/tmp/fp8ml.patch" "$OUT/fp8ml.patch"
printf '2094d80696a215f100433834fcff2a945f51d7a7 + fp8ml.patch sha256 %s\n' \
    "$(sha256sum "$OUT/fp8ml.patch" | cut -d' ' -f1)" > "$SRC/SOURCE_REVISION"
cd "$SRC"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    printf 'FP8ML_GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf '%s=0\n' "$name" >> "$OUT/status.txt"
        printf 'FP8ML_GATE_PASS %s\n' "$name"
    else
        local status=$?
        printf '%s=%s\n' "$name" "$status" >> "$OUT/status.txt"
        printf 'FP8ML_GATE_FAIL %s exit=%s\n' "$name" "$status"
        return "$status"
    fi
}
run fmt cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# Absolute-toolchain PTX recipe from RT/inputs/headbundle2.sh, owned target dir.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes-raw.ptx"
cp "$OUT/probes-raw.ptx" "$OUT/probes.ptx"
# headbundle2.sh register caps, applied to the shipped PTX.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
# The loader's own transform (prepare_ptx, now including fp8_mainloop launch bounds).
run ptx-export "$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared"
run ptxas ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin"
# Post-ptxas checks (also runnable alone as fp8ml-gates-post.sh on an existing OUT).
grep -q '\.entry fp8_gemm_tail_partial_producer(' "$OUT/prepared/transformed.ptx"
awk '/\.entry fp8_gemm_tail_partial_producer\(/{f=1} f&&/^\.maxn/{print} f&&/^\{/{exit}' \
    "$OUT/prepared/transformed.ptx" > "$OUT/producer-directives.txt"
grep -qx '.maxntid 288, 1, 1' "$OUT/producer-directives.txt"
grep -qx '.maxnreg 168' "$OUT/producer-directives.txt"
# Changed and new entries: zero stack, spill stores and spill loads.
awk '
    /Function properties for / {
        name=$NF
        selected=(name ~ /^fp8_gemm_tail_(partial|reduce|partial_producer)$/ ||
                  name ~ /^fp8_a8_prefill_tma_mxf8_t128r256(_pair)?$/)
    }
    selected && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    selected && /Used [0-9]+ registers/ { print name ": " $0 }
    END { if (count != 5 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
# Whole-module spill inventory against the control (HEAD) build of the same recipe.
awk '/Function properties for /{n=$NF} /bytes stack frame/ && ($5 != 0 || $9 != 0) {print n": "$0}' \
    "$OUT/ptxas.log" | sort > "$OUT/spills-fp8ml.txt"
awk '/Function properties for /{n=$NF} /bytes stack frame/ && ($5 != 0 || $9 != 0) {print n": "$0}' \
    "$RT/helper-splitk-gates/control-head/ptxas.log" | sort > "$OUT/spills-head.txt"
if diff "$OUT/spills-head.txt" "$OUT/spills-fp8ml.txt" > "$OUT/spills-diff.txt"; then
    echo CONTROL_SPILLS_IDENTICAL >> "$OUT/spills-diff.txt"
else
    # Pre-existing kv-grouped spill flips are allowed only for entries outside this change.
    if grep -E '^[<>] (fp8_gemm_tail|fp8_a8_prefill_tma_mxf8_t128r256)' "$OUT/spills-diff.txt"; then exit 1; fi
    echo CONTROL_SPILLS_DIFFER_OUTSIDE_CHANGE >> "$OUT/spills-diff.txt"
fi
# Consumer hot-loop census of the new entry vs the current entries (SASS).
for f in fp8_gemm_tail_partial_producer fp8_gemm_tail_partial fp8_a8_prefill_tma_mxf8_t128r256; do
    cuobjdump -sass -fun "$f" "$OUT/probes.cubin" > "$OUT/sass-$f.txt"
done
cp "$SRC/SOURCE_REVISION" "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin SOURCE_REVISION fp8ml.patch > SHA256SUMS)
printf 'FP8ML_GATES_PASS\n'
