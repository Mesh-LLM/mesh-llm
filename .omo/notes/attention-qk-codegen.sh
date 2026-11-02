#!/usr/bin/env bash
# Parent-run CPU-only screen. Never run a CUDA kernel or build the host.
# Usage: bash attention-qk-codegen.sh RT FROZEN_BUNDLE
# Parent stages only the four patched kernel files in RT/inputs/qk-address-candidate/.
set -euo pipefail
[[ $# == 2 ]] || {
    printf 'usage: bash %s RT FROZEN_BUNDLE\n' "$0" >&2
    exit 2
}
RT=$(realpath -e "$1")
BUNDLE=$(realpath -e "$2")
SCRIPT=$(realpath -e "$0")
ARCHIVE="$RT/final-tree-d712954489.tar"
OVERLAY="$RT/inputs/qk-address-candidate"
BASE="$RT/qk-source-d712-address"
TREE="$BASE/tree"
OUT="$BASE/out"
TARGET="$BASE/target"
TC="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu"
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export RUSTC="$TC/bin/rustc" RUSTC_WRAPPER=
FILES=(
    attention_prompt_fp8_mma_v2_ops.rs
    attention_prompt_fp8_mma_v2.rs
    attention_prompt_fp8_mma_v3.rs
    attention_prompt_fp8_mma_vio.rs
)
test -s "$ARCHIVE"
test -s "$BUNDLE/probes.ptx"
test -d "$OVERLAY"
test -x "$TC/bin/rustc"
test -x "$TC/bin/cargo"
test -x /opt/cuda/bin/ptxas
test -x /opt/cuda/bin/nvdisasm
for cmd in flock just python3 sha256sum tar perl; do
    command -v "$cmd" >/dev/null
done
for file in "${FILES[@]}"; do
    test -s "$OVERLAY/$file"
    [[ ! -L "$OVERLAY/$file" ]] || { printf 'overlay symlink refused: %s\n' "$file" >&2; exit 1; }
done
# No GPU lock: this script only compiles and disassembles offline.
exec 8>/tmp/mesh-specialize-build.lock
flock -x -w 86400 8
# Refuse all previous attempts, including partial runs and dangling symlinks.
for path in "$BASE" "$TREE" "$OUT" "$TARGET"; do
    [[ ! -e $path && ! -L $path ]] || {
        printf 'refusing existing output: %s\n' "$path" >&2
        exit 1
    }
done
mkdir "$BASE"
mkdir "$TREE" "$OUT" "$TARGET"
sha256sum "$ARCHIVE" "$SCRIPT" "$BUNDLE/probes.ptx" > "$OUT/input-hashes.sha256"
for file in "${FILES[@]}"; do
    sha256sum "$OVERLAY/$file" >> "$OUT/input-hashes.sha256"
done
printf 'archive=%s\noverlay=%s\nfrozen_bundle=%s\ntree=%s\ntarget=%s\n' \
    "$ARCHIVE" "$OVERLAY" "$BUNDLE" "$TREE" "$TARGET" > "$OUT/inputs.txt"
"$TC/bin/rustc" --version --verbose > "$OUT/rustc-version.txt"
"$TC/bin/cargo" --version --verbose > "$OUT/cargo-version.txt"
/opt/cuda/bin/ptxas --version > "$OUT/ptxas-version.txt" 2>&1
/opt/cuda/bin/nvdisasm --version > "$OUT/nvdisasm-version.txt" 2>&1
# Require a root-relative, non-link archive before extraction into the isolated tree.
python3 - "$ARCHIVE" > "$OUT/archive-check.txt" <<'PY'
import pathlib
import sys
import tarfile
with tarfile.open(sys.argv[1]) as archive:
    members = archive.getmembers()
    for member in members:
        path = pathlib.PurePosixPath(member.name)
        if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
            raise SystemExit(f'unsafe archive member: {member.name}')
    if not members:
        raise SystemExit('empty archive')
    print(f'PASS root-relative regular files/directories: {len(members)} members')
PY
tar xf "$ARCHIVE" -C "$TREE"
KERNELS="$TREE/crates/mesh-specialize/kernels/nvptx"
test -s "$KERNELS/Cargo.toml"
for file in "${FILES[@]}"; do
    test -f "$KERNELS/$file"
    sha256sum "$KERNELS/$file" >> "$OUT/frozen-kernel-hashes.sha256"
    cp "$OVERLAY/$file" "$KERNELS/$file"
    cmp "$OVERLAY/$file" "$KERNELS/$file"
    sha256sum "$KERNELS/$file" >> "$OUT/candidate-kernel-hashes.sha256"
done
# Inputs must remain stable through copying and extraction.
sha256sum -c "$OUT/input-hashes.sha256" > "$OUT/input-verification-before.txt"
cp "$BUNDLE/probes.ptx" "$OUT/frozen.ptx"
export TMPDIR="$TARGET/tmp" CARGO_TARGET_DIR="$TARGET"
mkdir "$TMPDIR"
(
    cd "$TREE"
    RUSTFLAGS='-Ctarget-cpu=sm_120a' \
        just with-lld "$TC/bin/cargo" build \
        --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
        --target-dir "$TARGET" > "$OUT/ptx-build.log" 2>&1
)
cp "$TARGET/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/candidate-raw.ptx"
cp "$OUT/candidate-raw.ptx" "$OUT/candidate.ptx"
# Exact three packaging transformations from attention-sliced-build.sh.
# Never modify frozen PTX or an existing attention bundle. Missing entries are fatal.
perl -0pi -e '
    $a = s/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g;
    $b = s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g;
    $c = s/(\.entry nvfp4_a4_swiglu_prefill_t128ldm_r128_w16\([^)]*\))/$1\n.maxntid 512, 1, 1\n.maxnreg 128/g;
    die "missing launch-bound transformation entry\n" unless $a && $b && $c;
' "$OUT/candidate.ptx"
# No xtask/host build or loader transforms: this is the three-cap offline screen.
for arm in frozen candidate; do
    /opt/cuda/bin/ptxas --gpu-name sm_120a --verbose "$OUT/$arm.ptx" \
        -o "$OUT/$arm.cubin" > "$OUT/$arm-ptxas.log" 2>&1
    /opt/cuda/bin/nvdisasm "$OUT/$arm.cubin" \
        > "$OUT/$arm.sass" 2> "$OUT/$arm-nvdisasm.log"
done
python3 - "$OUT" > "$OUT/comparison.txt" <<'PY'
import pathlib
import re
import sys
out = pathlib.Path(sys.argv[1])
entries = (
    'attention_prompt_fp8_mma_v2_k_rotated',
    'attention_prompt_fp8_mma_v3_k_rotated',
    'attention_prompt_fp8_mma_v3_k_rotated_vio',
)
print('Offline codegen/resource report only. No operator, safety, or performance verdict.')
print('Counts cover entire entry bodies, not isolated QK loops. IADD includes IADD3 variants.')
print('No loader transforms applied beyond the three packaging caps; no host ABI change.')
print('Device qualification requires separate frozen d712 modules, not v3-versus-VIO alone.')
for arm in ('frozen', 'candidate'):
    sass = (out / f'{arm}.sass').read_text()
    log = (out / f'{arm}-ptxas.log').read_text()
    sections = list(re.finditer(r'^\s*\.section\s+\.text\.([^,\s]+)', sass, re.M))
    blocks = list(re.finditer(r"ptxas info\s*:\s*Compiling entry function '([^']+)'", log))
    for entry in entries:
        hits = [i for i, section in enumerate(sections) if section.group(1) == entry]
        if len(hits) != 1:
            raise SystemExit(f'{arm}: missing/duplicate SASS section for {entry}')
        i = hits[0]
        body = sass[sections[i].start():sections[i + 1].start() if i + 1 < len(sections) else len(sass)]
        (out / f'{arm}-{entry}.sass').write_text(body)
        hits = [i for i, block in enumerate(blocks) if block.group(1) == entry]
        if len(hits) != 1:
            raise SystemExit(f'{arm}: missing/duplicate ptxas resource block for {entry}')
        i = hits[0]
        resources = log[blocks[i].start():blocks[i + 1].start() if i + 1 < len(blocks) else len(log)]
        (out / f'{arm}-{entry}-resources.txt').write_text(resources)
        spill = re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', resources)
        regs = re.search(r'Used (\d+) registers', resources)
        if not spill or not regs:
            raise SystemExit(f'{arm}: unrecognized resource format for {entry}; inspect full log')
        # Instruction lines begin with an address comment, optional predicate, then opcode.
        opcodes = re.findall(r'^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]*)', body, re.M)
        if not opcodes:
            raise SystemExit(f'{arm}: no parsed instructions for {entry}')
        counts = {name: sum(op.split('.')[0].startswith(name) for op in opcodes)
                  for name in ('MOV', 'IADD', 'LDSM', 'QMMA')}
        print(f'{arm} {entry}: registers={regs.group(1)} stack_bytes={spill.group(1)} '
              f'spill_store_bytes={spill.group(2)} spill_load_bytes={spill.group(3)} '
              + ' '.join(f'{key}={value}' for key, value in counts.items()))
        print(resources.rstrip())
print('Review spills, registers, address chains, and exact QK order before any candidate bundle.')
PY
sha256sum -c "$OUT/input-hashes.sha256" > "$OUT/input-verification-after.txt"
# Snapshot the file list before opening SHA256SUMS, avoiding self-inclusion.
python3 - "$OUT" <<'PY'
import hashlib
import pathlib
import sys
out = pathlib.Path(sys.argv[1])
files = sorted(path for path in out.iterdir() if path.is_file() and path.name != 'SHA256SUMS')
with (out / 'SHA256SUMS').open('w') as manifest:
    for path in files:
        manifest.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n')
PY
(cd "$OUT" && sha256sum -c SHA256SUMS > /dev/null)
printf 'QK_CODEGEN_SCREEN_DONE out=%s comparison=%s\n' "$OUT" "$OUT/comparison.txt"
