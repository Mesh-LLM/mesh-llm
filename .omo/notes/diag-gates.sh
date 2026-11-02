#!/usr/bin/env bash
# CPU-only gates for splitk3 / pdl2 (never touches CUDA or the GPU lock).
# Usage: bash diag-gates.sh splitk3|pdl2
# Source: fresh RT/tmp/head-6aec9da837.tgz archive + RT/tmp/<name>.patch into RT/helper-<name>.
set -euo pipefail
NAME=${1:?splitk3 or pdl2}
case $NAME in splitk3 | pdl2) ;; *) echo "bad name $NAME" >&2; exit 2 ;; esac
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-$NAME
OUT=$RT/helper-$NAME-gates
PATCH=$RT/tmp/$NAME.patch
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-$NAME
rm -rf "$SRC" "$OUT"
mkdir -p "$SRC" "$OUT"
tar -xzf "$RT/tmp/head-6aec9da837.tgz" -C "$SRC"
cd "$SRC"
git apply --check "$PATCH"
git apply "$PATCH"
printf '6aec9da837 + %s.patch sha256 %s\n' "$NAME" "$(sha256sum "$PATCH" | cut -d' ' -f1)" > SOURCE_REVISION
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    printf 'GATE_START %s %s\n' "$NAME" "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf '%s=0\n' "$name" >> "$OUT/status.txt"
        printf 'GATE_PASS %s %s\n' "$NAME" "$name"
    else
        local status=$?
        printf '%s=%s\n' "$name" "$status" >> "$OUT/status.txt"
        printf 'GATE_FAIL %s %s exit=%s\n' "$NAME" "$name" "$status"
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
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
run ptx-export "$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared"
run ptxas ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin"
if [[ $NAME == splitk3 ]]; then
    selected='^fp8_gemm_tail_(triple_)?(partial|reduce)$'
    expected=4
else
    # The newly audited wide draft norms; wait/trigger presence is checked below.
    selected='^mtp_(embedding|residual)_norm_wide$'
    expected=2
    python3 - "$OUT/probes.ptx" > "$OUT/pdl-entries.txt" <<'PY'
import re, sys
ptx = open(sys.argv[1]).read()
src = open('crates/mesh-specialize/src/kernels/pdl.rs').read()
block = src.split('pub(crate) const ENTRIES: &[&str] = &[', 1)[1].split('];', 1)[0]
entries = re.findall(r'"([a-z0-9_]+)"', block)
bodies = {}
for chunk in ptx.split('.entry ')[1:]:
    bodies[re.split(r'[(\s]', chunk, 1)[0]] = chunk
bad = []
for name in entries:
    body = bodies.get(name)
    ok = body is not None and body.count('griddepcontrol.wait;') >= 1 \
        and body.count('griddepcontrol.launch_dependents;') >= 1
    print(f"{name}\t{'present' if body else 'MISSING'}\t{'ok' if ok else 'FAIL'}")
    if not ok:
        bad.append(name)
print(f"entries={len(entries)} failed={len(bad)}")
sys.exit(1 if bad else 0)
PY
fi
awk -v selected="$selected" -v expected="$expected" '
    /Function properties for / { name=$NF; hit=(name ~ selected) }
    hit && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    hit && /Used [0-9]+ registers/ { print name ": " $0 }
    END { if (count != expected || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
cp "$SRC/SOURCE_REVISION" "$OUT/SOURCE_REVISION"
cp "$PATCH" "$OUT/$NAME.patch"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin SOURCE_REVISION > SHA256SUMS)
printf 'GATES_PASS %s\n' "$NAME"
