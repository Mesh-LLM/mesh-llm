#!/usr/bin/env bash
# CPU-only Carrack gates + release bundle for the FP8 prompt Q-code shared store (pattn-sts).
# Tree: RT/helper-pattn-sts/tree = git archive 577b99011e + pattn-sts.patch.
# Base: RT/helper-pattn-sts/base = git archive 577b99011e (nvptx only, for the SASS "before").
# Never touches the GPU. Holds /tmp/mesh-specialize-build.lock around every cargo invocation.
# Own target dir. Bundle recipe = RT/inputs/build-bundle.sh (release xtask, sm_120a nvptx,
# the three .maxnreg caps), published only when every gate passes.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
H=$RT/helper-pattn-sts; TREE=$H/tree; BASE=$H/base; OUT=$RT/helper-pattn-sts-gates; LOG=$H/gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-pattn-sts
mkdir -p "$LOG"
exec 8>/tmp/mesh-specialize-build.lock; flock 8
echo "GATES_START $(date -Is)"
step() { # name cmd...
    local name=$1; shift
    "$@" > "$LOG/$name.log" 2>&1; local rc=$?
    echo "GATE $name rc=$rc"; return $rc
}
nvptx() { # tree target-dir
    (cd "$1" && env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' \
        "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$2")
}
# Bundle post-processing (build-bundle.sh), then the loader's entry bounds for ptxas.
bound() { # in.ptx probes.ptx bounded.ptx
    cp "$1" "$2"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$2"
    python3 - "$2" "$3" <<'PY'
import sys
s = open(sys.argv[1]).read()
for k in ("attention_prompt_fp8_mma_v3_k_rotated", "attention_prompt_fp8_mma_v3_k_rotated_vio"):
    i = s.index(".visible .entry " + k + "(")
    c = s.index(")", i) + 1
    s = s[:c] + "\n.maxntid 256, 1, 1\n.maxnreg 255\n" + s[c:]
open(sys.argv[2], "w").write(s)
PY
}
fail=0
step nvptx-base nvptx "$BASE" "$H/nvptx-base" || fail=1
step nvptx nvptx "$TREE" "$H/nvptx" || fail=1
for side in base new; do
    if [[ $side == base ]]; then P=$H/nvptx-base/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx
    else P=$H/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx; fi
    [[ -s $P ]] || { echo "GATE ptx-$side missing"; fail=1; continue; }
    bound "$P" "$LOG/probes-$side.ptx" "$LOG/bounded-$side.ptx"
    step "ptxas-$side" ptxas -arch=sm_120a -O3 -v "$LOG/bounded-$side.ptx" -o "$LOG/bounded-$side.cubin" || fail=1
    for k in attention_prompt_fp8_mma_v3_k_rotated_vio attention_prompt_fp8_mma_v3_k_rotated; do
        grep -A3 "entry function '$k'" "$LOG/ptxas-$side.log" | tee "$LOG/resource-$side-$k.txt"
        grep -q "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" "$LOG/resource-$side-$k.txt" \
            || { echo "GATE spill $side $k FAIL"; fail=1; }
        f=$LOG/$side-${k##*_}.sass
        cuobjdump -sass -fun "$k" "$LOG/bounded-$side.cubin" > "$f" 2>&1
        # Shared/global memory opcode histogram and every STS with its operands.
        echo "$side $k $(grep -oE '\b(STS|LDS|LDSM|STG|LDG|LDGSTS)[A-Z0-9_.]*' "$f" | sort | uniq -c | tr -s ' ' | tr '\n' ';')" \
            >> "$LOG/sass-memops.txt"
        grep -E '\bSTS' "$f" | sed -E 's#/\*[0-9a-f]+\*/##; s/ +;.*//; s/^ +//' > "$LOG/$side-${k##*_}-sts.txt"
    done
done
cat "$LOG/sass-memops.txt"
# SASS gate (vio): the base has two 32-bit Q-code STS ([Rx] and [Rx+0x4]); the new entry has none
# of that pair and one more STS.64; every other shared opcode count is unchanged.
python3 - "$LOG" <<'PY' | tee "$LOG/sass-gate.txt"
import collections, re, sys
log = sys.argv[1]
def ops(side, k):
    t = open(f"{log}/{side}-{k}.sass").read()
    return collections.Counter(re.findall(r"\b((?:STS|LDS|LDSM)[A-Z0-9_.]*)", t))
ok = True
for k in ("vio", "rotated"):
    b, n = ops("base", k), ops("new", k)
    delta = {o: n[o] - b[o] for o in set(b) | set(n) if n[o] != b[o]}
    print(k, "base", dict(sorted(b.items())), "new", dict(sorted(n.items())), "delta", delta)
    want = {"STS": -2, "STS.64": 1} if k == "vio" else {}
    if delta != want:
        print("SASS_GATE_FAIL", k, "delta", delta, "want", want); ok = False
print("SASS_GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
(( ${PIPESTATUS[0]} == 0 )) || fail=1
cd "$TREE" || exit 2
step fmt just with-lld cargo fmt --all --check || fail=1
step test just with-lld cargo test -p mesh-specialize --lib || fail=1
grep -E "^test result:" "$LOG/test.log" | tail -2
step clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings || fail=1
step xtask just with-lld cargo build --release -p xtask || fail=1
if (( fail == 0 )); then
    rm -rf "$OUT"; mkdir "$OUT"
    cp "$LOG/probes-new.ptx" "$OUT/probes.ptx"
    cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
    echo "577b99011e+pattn-sts.patch sha256=$(sha256sum "$H/pattn-sts.patch" | cut -d' ' -f1)" > "$OUT/SOURCE_REVISION"
    (cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
    echo "maxnreg_caps=$(grep -c '^\.maxnreg' "$OUT/probes.ptx")"
    cat "$OUT/SHA256SUMS"
fi
echo "GATES_END fail=$fail $(date -Is)"
exit $fail
