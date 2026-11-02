#!/usr/bin/env bash
# Helper gates for mtpops rebased onto e7f863fe14 (mtpops3). Cargo and CPU tools only, no GPU.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-mtpops3" TMPDIR="$RT/tmp"
cd "$RT/helper-mtpops3"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
OUT="$RT/helper-mtpops3-gates"
mkdir -p "$OUT" target/specialize
run() {
    local name=$1
    shift
    printf 'GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then printf 'GATE_PASS %s\n' "$name"; else printf 'GATE_FAIL %s\n' "$name"; exit 1; fi
}
run fmt cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# PTX recipe of RT/inputs/headbundle2.sh (absolute toolchain, same maxnreg caps).
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
run ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
# Zero stack and zero spills for every entry the MTP selectors launch.
awk '
    /Function properties for / {
        name=$NF
        selected=(name ~ /^(mtp_(embedding|residual)_norm_wide|attention_split_fine_bf16_mma(_position)?|fp8_kv_verify_v2_merge)$/)
    }
    selected && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    END { if (count != 5 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
grep -A2 -E 'Compiling entry function .(mtp_(embedding|residual)_norm_wide|attention_split_fine_bf16_mma(_position)?|fp8_kv_verify_v2_merge).' \
    "$OUT/ptxas.log" | grep -E 'Compiling|Used' >> "$OUT/candidate-resources.txt" || true
printf 'GATE_PASS resources\n'
# SASS: no predicated barrier in any entry the MTP attention path launches.
: > "$OUT/sass-barriers.txt"
for f in attention_split_fine_bf16_mma attention_split_fine_bf16_mma_position fp8_kv_verify_v2_merge \
    mtp_embedding_norm_wide mtp_residual_norm_wide; do
    cuobjdump -sass -fun "$f" "$OUT/probes.cubin" > "$OUT/$f.sass"
    total=$(grep -cE '\bBAR\.' "$OUT/$f.sass" || true)
    predicated=$(grep -cE '@!?U?P[0-9T]+ +BAR\.' "$OUT/$f.sass" || true)
    printf '%s barriers=%s predicated=%s\n' "$f" "$total" "$predicated" >> "$OUT/sass-barriers.txt"
    grep -nE '\bBAR\.' "$OUT/$f.sass" | sed "s/^/$f: /" >> "$OUT/sass-barriers.txt"
    if (( predicated != 0 )) || { [[ $f == attention_* ]] && (( total == 0 )); }; then printf 'GATE_FAIL sass %s\n' "$f"; exit 1; fi
done
printf 'GATE_PASS sass\n'
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
cp SOURCE_REVISION "$OUT/SOURCE_REVISION"
cp ../tmp/mtpops-rebased.patch "$OUT/mtpops-rebased.patch"
(cd "$OUT" && sha256sum xtask probes.ptx probes.cubin SOURCE_REVISION mtpops-rebased.patch > SHA256SUMS)
printf 'MTPOPS3_GATES_PASS\n'
