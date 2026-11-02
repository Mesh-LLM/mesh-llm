#!/usr/bin/env bash
# CPU-only Carrack gates + release bundle for MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO.
# Tree: RT/helper-pattn-auto/tree = git archive a774762e87 + prefill-attn-auto.patch. Never touches the GPU.
# Holds /tmp/mesh-specialize-build.lock around every cargo invocation. Own target dir.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
H=$RT/helper-pattn-auto; TREE=$H/tree; OUT=$RT/helper-pattn-auto-gates; LOG=$H/gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-pattn
mkdir -p "$LOG"
cd "$TREE" || exit 2
exec 8>/tmp/mesh-specialize-build.lock; flock 8
echo "GATES_START $(date -Is)"
step() { # name cmd...
    local name=$1; shift
    "$@" > "$LOG/$name.log" 2>&1; local rc=$?
    echo "GATE $name rc=$rc"; return $rc
}
fail=0
step nvptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$H/nvptx" || fail=1
PTX=$H/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx
if [[ -s $PTX ]]; then
    # Same post-processing as final-bundle-build.sh, then the loader transform for ptxas.
    cp "$PTX" "$LOG/probes.ptx"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$LOG/probes.ptx"
    python3 - "$LOG/probes.ptx" "$LOG/bounded.ptx" <<'PY'
import sys
s = open(sys.argv[1]).read()
for k in ("attention_prompt_fp8_mma_v3_k_rotated", "attention_prompt_fp8_mma_v3_k_rotated_vio"):
    i = s.index(".visible .entry " + k + "(")
    c = s.index(")", i) + 1
    s = s[:c] + "\n.maxntid 256, 1, 1\n.maxnreg 255\n" + s[c:]
open(sys.argv[2], "w").write(s)
PY
    step ptxas ptxas -arch=sm_120a -O3 -v "$LOG/bounded.ptx" -o "$LOG/bounded.cubin" || fail=1
    for k in attention_prompt_fp8_mma_v3_k_rotated_vio attention_prompt_fp8_mma_v3_k_rotated; do
        grep -A3 "entry function '$k'" "$LOG/ptxas.log" | tee "$LOG/resource-$k.txt"
        grep -q "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" "$LOG/resource-$k.txt" \
            || { echo "GATE spill $k FAIL"; fail=1; }
    done
    cuobjdump -sass -fun attention_prompt_fp8_mma_v3_k_rotated_vio "$LOG/bounded.cubin" > "$LOG/vio.sass" 2>&1
    cuobjdump -sass -fun attention_prompt_fp8_mma_v3_k_rotated "$LOG/bounded.cubin" > "$LOG/v3.sass" 2>&1
    for f in v3 vio; do
        echo "$f $(grep -oE '(LDG|STG)[A-Z0-9_.]*' "$LOG/$f.sass" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
    done | tee "$LOG/sass-memops.txt"
fi
step fmt just with-lld cargo fmt --all --check || fail=1
step test just with-lld cargo test -p mesh-specialize --lib || fail=1
grep -E "^test result:" "$LOG/test.log" | tail -2
step clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings || fail=1
step xtask just with-lld cargo build --release -p xtask || fail=1
if (( fail == 0 )); then
    rm -rf "$OUT"; mkdir "$OUT"
    cp "$LOG/probes.ptx" "$OUT/probes.ptx"
    cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
    echo "a774762e87+prefill-attn-auto.patch sha256=$(sha256sum "$H/prefill-attn-auto.patch" | cut -d' ' -f1)" > "$OUT/SOURCE_REVISION"
    (cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
    cat "$OUT/SHA256SUMS"
fi
echo "GATES_END fail=$fail $(date -Is)"
exit $fail
