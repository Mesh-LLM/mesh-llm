#!/usr/bin/env bash
# CPU/compiler-only gates for the pdlv-auto candidate: HEAD a8f0018ee2 + .omo/notes/pdlv-auto.patch
# (MESH_SPECIALIZE_PDL unset = auto: verify scope where valid). Never touches the GPU or its lock.
# Bundle recipe copied from RT/inputs/build-bundle.sh (release xtask, sm_120a nvptx, build-std core,
# .maxnreg caps), own target dir, under the build lock. Run on Carrack.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-pdlv-auto" TMPDIR="$RT/tmp"
SRC=$RT/helper-pdlv-auto
BASE=$RT/helper-pdlv-auto-base
OUT=$RT/helper-pdlv-auto-gates
PATCH=$RT/tmp/pdlv-auto.patch
exec 8>/tmp/mesh-specialize-build.lock
flock 8
mkdir -p "$OUT"
cp "$RT/helper-pdlv-gates/pdl-order.py" "$RT/helper-pdlv-gates/resource-compare.py" "$OUT/"
gate() {
    local name=$1
    shift
    printf 'START %s %s\n' "$name" "$(date -Is)"
    if ! "$@" > "$OUT/$name.log" 2>&1; then
        printf 'FAIL %s (see %s)\n' "$name" "$OUT/$name.log"
        exit 1
    fi
    printf 'PASS %s %s\n' "$name" "$(date -Is)"
}
ptx() { # tree out
    (cd "$1" && mkdir -p target/specialize &&
        RUSTC="$TC/bin/rustc" RUSTC_WRAPPER='' RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build \
            --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda \
            -Zbuild-std=core --release --target-dir target/specialize/nvptx)
    cp "$1/target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$2"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$2"
}
# Every VERIFY_ENTRIES entry: griddepcontrol.wait is the first PTX global-memory/dependency op, and
# the trigger is last on every path: each launch_dependents falls through to `ret` with no global
# op or branch in between (pdl-order.py semantics; LLVM may lay out the shared `trigger; ret` exit
# block early in the text and branch back to it, so text order after it is not execution order).
# The entry count must be 40 so an empty list cannot pass.
verify_first_last() {
    python3 "$OUT/pdl-order.py" "$OUT/probes.ptx" "$SRC/crates/mesh-specialize/src/kernels/pdl.rs"
    python3 - "$OUT/probes.ptx" "$SRC/crates/mesh-specialize/src/kernels/pdl.rs" <<'PY'
import re, sys
ptx, src = open(sys.argv[1]).read(), open(sys.argv[2]).read()
names = re.findall(r'"([a-z0-9_]+)"', re.search(r"VERIFY_ENTRIES: &\[&str\] = &\[(.*?)\];", src, re.S).group(1))
bodies = {re.split(r"[(\s]", c, maxsplit=1)[0]: c for c in ptx.split(".entry ")[1:]}
op = re.compile(r"^\s*(?:@!?%p\d+\s+)?(ld\.(?!param|shared|local|const)\S*|st\.(?!shared|local|param)\S*"
                r"|atom\.(?!shared)\S*|red\.(?!shared)\S*|cp\.async\.(?!wait|commit)\S*|griddepcontrol\.\w+)", re.M)
branch = re.compile(r"^\s*(?:@!?%p\d+\s+)?bra", re.M)
def tail_ok(tail):
    end = tail.find("ret;")
    return end >= 0 and not op.search(tail[:end]) and not branch.search(tail[:end])
bad = []
for n in names:
    body = bodies.get(n, "")
    ops = [m.group(1) for m in op.finditer(body)]
    tails = body.split("griddepcontrol.launch_dependents;")[1:]
    if not ops or ops[0] != "griddepcontrol.wait" or not tails or not all(map(tail_ok, tails)):
        bad.append(n)
print(f"VERIFY_FIRST_LAST entries={len(names)} bad={bad}")
sys.exit(1 if bad or len(names) != 40 else 0)
PY
}
cd "$SRC"
gate fmt just with-lld cargo fmt --all --check
gate test just with-lld cargo test -p mesh-specialize --lib
gate clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
gate tools just with-lld cargo build --release -p xtask
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
gate ptx ptx "$SRC" "$OUT/probes.ptx"
grep -c '^\.maxnreg' "$OUT/probes.ptx" > "$OUT/maxnreg-caps.txt"
{ cat "$SRC/ARCHIVE_REVISION"; echo "patch=.omo/notes/pdlv-auto.patch sha256=$(sha256sum "$PATCH" | cut -d' ' -f1)"; } \
    > "$OUT/SOURCE_REVISION"
gate ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
mkdir -p "$OUT/head"
gate head-ptx ptx "$BASE" "$OUT/head/probes.ptx"
gate head-ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/head/probes.ptx" -o "$OUT/head/probes.cubin"
gate resources python3 "$OUT/resource-compare.py" "$OUT/head-ptxas.log" "$OUT/ptxas.log"
gate order verify_first_last
(cd "$OUT" && sha256sum xtask probes.ptx probes.cubin SOURCE_REVISION > SHA256SUMS && sha256sum -c SHA256SUMS) \
    > "$OUT/sha256-check.log"
cat "$OUT/SHA256SUMS" "$OUT/sha256-check.log"
printf 'PDLV_AUTO_GATES_PASS\n'
