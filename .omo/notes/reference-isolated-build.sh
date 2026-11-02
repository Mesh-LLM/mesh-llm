#!/usr/bin/env bash
# Parent-reviewed execution only. No GPU use, service edits, or existing-build writes.
# bash reference-isolated-build.sh ABS_NINFER_SOURCE NEW_ABS_ROOT
# Source contract: pinned apps/CMakeLists.txt defines ninfer-perplexity; the
# rtx5090-release preset enables engine/apps without tests or benchmarks.
# Dependencies.cmake uses vendored headers/libraries, not FetchContent/downloads.
# Prerequisites: Linux x86_64, Bash >=4.4, CMake >=3.28, Ninja, CUDA supporting
# sm_120a, C++20, pkg-config, hwloc>=2.5, liburing>=2.5, JPEG, FFmpeg libraries
# (libavformat/libavcodec/libavutil/libswscale), libcurl>=7.85, Python3, Git,
# tar, flock, setsid, ldd, and the pinned tree's complete vendored third_party.
# Failed roots are retained. This establishes NEW evidence, never historical exits.
set -Eeuo pipefail
umask 077
[[ $# == 2 && $1 == /* && $2 == /* ]] || { printf 'usage: %s ABS_NINFER_SOURCE NEW_ABS_ROOT\n' "$0" >&2; exit 2; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { printf 'requires Linux x86_64\n' >&2; exit 2; }
(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) || exit 2
for tool in realpath git tar python3 cmake ninja pkg-config flock setsid ldd; do command -v "$tool" >/dev/null; done
NI=$(realpath -e -- "$1")
PARENT=$(realpath -e -- "$(dirname -- "$2")")
NAME=$(basename -- "$2")
[[ $NAME != . && $NAME != .. && -n $NAME ]] || exit 2
ROOT="$PARENT/$NAME"
[[ $1 == "$NI" && $2 == "$ROOT" && $(dirname -- "$2") == "$PARENT" ]] || {
    printf 'source and output paths must be canonical, without symlink aliases or dot components\n' >&2
    exit 2
}
[[ $ROOT != "$NI" && $ROOT != "$NI/"* ]] || { printf 'output root must be outside source tree\n' >&2; exit 2; }
[[ ! -e $ROOT && ! -L $ROOT ]] || { printf 'root already exists: %s\n' "$ROOT" >&2; exit 2; }
PIN=2c94555b8a74c3feff25df8a50b767c22961e559
# Use the existing host build lock, without waiting behind an active matrix/build.
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9 || { printf 'build lock busy; parent must schedule serially\n' >&2; exit 2; }
mkdir -- "$ROOT"
ROOT=$(realpath -e -- "$ROOT")
PHASE=preflight
CHILD=
POSTCHECK=not_run
finish() {
    local rc=$?
    trap - EXIT HUP INT TERM
    printf '%s\n' "$POSTCHECK" > "$ROOT/postcheck.exit"
    printf '%s\n' "$rc" > "$ROOT/wrapper.exit"
    printf 'retained_root=%s wrapper_exit=%s phase=%s\n' "$ROOT" "$rc" "$PHASE"
    exit "$rc"
}
signal_exit() {
    local signal=$1 code=$2 native=0
    trap '' HUP INT TERM
    if [[ -n $CHILD ]]; then
        kill -"$signal" -- "-$CHILD" 2>/dev/null || true
        wait "$CHILD" || native=$?
        printf '%s\n' "$native" > "$ROOT/$PHASE.exit"
    fi
    printf '%s\n' "$signal" > "$ROOT/wrapper.signal"
    exit "$code"
}
trap finish EXIT
trap 'signal_exit HUP 129' HUP
trap 'signal_exit TERM 143' TERM
trap 'signal_exit INT 130' INT
mkdir "$ROOT/src" "$ROOT/tmp" "$ROOT/home" "$ROOT/cache" "$ROOT/node-cache" "$ROOT/bun-cache" "$ROOT/cuda-cache"
export TMPDIR="$ROOT/tmp" NODE_COMPILE_CACHE="$ROOT/node-cache" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/bun-cache"
export PYTHONDONTWRITEBYTECODE=1
# Only this explicit list is inherited or recorded. No arbitrary environment dump.
BUILD_ENV=("PATH=$PATH" "HOME=$ROOT/home" "TMPDIR=$TMPDIR" "LANG=C" "LC_ALL=C"
    "XDG_CACHE_HOME=$ROOT/cache" "CUDA_CACHE_PATH=$ROOT/cuda-cache"
    "NODE_COMPILE_CACHE=$NODE_COMPILE_CACHE" "BUN_RUNTIME_TRANSPILER_CACHE_PATH=$BUN_RUNTIME_TRANSPILER_CACHE_PATH"
    "PYTHONDONTWRITEBYTECODE=1")
for key in CC CXX CUDACXX CUDAHOSTCXX CUDA_HOME CUDA_PATH CUDAToolkit_ROOT; do
    if [[ -v $key ]]; then BUILD_ENV+=("$key=${!key}"); fi
done
printf '%s\n' "${BUILD_ENV[@]}" > "$ROOT/build-environment.allowlist"
printf 'NINFER_* environment not inherited; preset selects rtx5090 and distributed defaults OFF.\n' > "$ROOT/ninfer-environment-policy.txt"
git_ro() { GIT_MASTER=1 GIT_OPTIONAL_LOCKS=0 git -C "$NI" "$@"; }
git_ro rev-parse HEAD > "$ROOT/source-head.txt"
[[ $(<"$ROOT/source-head.txt") == "$PIN" ]] || { printf 'source HEAD must equal exact pin\n' >&2; exit 2; }
git_ro status --porcelain=v1 --untracked-files=no > "$ROOT/source-status.before"
[[ ! -s $ROOT/source-status.before ]] || { printf 'tracked source must be clean\n' >&2; exit 2; }
git_ro diff --quiet HEAD --
git_ro ls-tree -r --full-tree "$PIN" > "$ROOT/pin-tree.txt"
if python3 - "$ROOT/pin-tree.txt" <<'PY'
import pathlib, sys
rows = pathlib.Path(sys.argv[1]).read_text().splitlines()
links = [r for r in rows if r.startswith('160000 ')]
print('\n'.join(links))
sys.exit(0 if links else 1)
PY
then
    printf 'prerequisite: pinned gitlinks require separately authenticated materialization; archive alone is insufficient\n' >&2
    exit 2
fi
git_ro ls-tree "$PIN" -- .gitmodules > "$ROOT/gitmodules-tree.txt"
git_ro archive --format=tar "$PIN" > "$ROOT/source.tar"
tar -xf "$ROOT/source.tar" -C "$ROOT/src"
for path in CMakeLists.txt CMakePresets.json cmake/Dependencies.cmake apps/CMakeLists.txt include/ninfer/engine.h; do
    test -s "$ROOT/src/$path"
done
cd "$ROOT/src"
# Inline inventory engine: bounded selected files, source/build trees and actual
# Ninja dependency/link paths; never recursively enumerate /usr or CUDA toolkits.
inventory() {
    env -i "${BUILD_ENV[@]}" python3 - "$ROOT" "$1" <<'PY'
import hashlib, json, os, pathlib, re, shlex, shutil, subprocess, sys
root = pathlib.Path(sys.argv[1]); mode = sys.argv[2]
def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()
def record(p):
    p = pathlib.Path(p).absolute()
    return {'path': str(p), 'resolved': str(p.resolve(strict=True)),
            'symlink': os.readlink(p) if p.is_symlink() else None, 'sha256': digest(p)}
def save(name, paths):
    rows = [record(p) for p in sorted(set(map(pathlib.Path, paths))) if p.is_file()]
    if not rows: raise SystemExit('empty inventory: ' + name)
    (root / name).write_text(json.dumps(rows, indent=2) + '\n')
def check(name):
    for old in json.loads((root / name).read_text()):
        if record(old['path']) != old: raise SystemExit('changed input: ' + old['path'])
if mode == 'source':
    save('source-files.json', (root / 'src').rglob('*'))
    save('source-archive.json', [root / 'source.tar'])
elif mode == 'tools':
    paths = []
    for name in ('cmake', 'ninja', 'pkg-config', 'cc', 'c++', 'nvcc', 'ar', 'ld', 'ranlib', 'git', 'tar', 'python3'):
        candidate = shutil.which(name)
        if not candidate: raise SystemExit('missing tool: ' + name)
        paths.append(pathlib.Path(candidate))
        r = subprocess.run([candidate, '--version'], capture_output=True)
        (root / ('tool-' + name.replace('+', 'x') + '.version')).write_bytes(r.stdout + r.stderr)
        if r.returncode: raise SystemExit('version probe failed: ' + name)
    for name in ('CC', 'CXX', 'CUDACXX', 'CUDAHOSTCXX'):
        if name in os.environ:
            argv = shlex.split(os.environ[name])
            if len(argv) != 1: raise SystemExit(name + ' must name one executable without flags')
            candidate = shutil.which(argv[0])
            if not candidate: raise SystemExit('missing compiler: ' + name)
            paths.append(pathlib.Path(candidate))
    save('tool-inputs.before.json', paths)
elif mode == 'configured':
    cache = (root / 'build/CMakeCache.txt').read_text()
    paths = []
    for line in cache.splitlines():
        m = re.match(r'(CMAKE_(?:C|CXX|CUDA)_COMPILER(?:_AR|_RANLIB)?|CMAKE_AR|CMAKE_LINKER|CMAKE_RANLIB|CMAKE_MAKE_PROGRAM):[^=]+=(.+)', line)
        if m:
            p = pathlib.Path(m[2])
            if not p.is_file(): raise SystemExit('unresolved configured tool: ' + m[2])
            paths.append(p)
    if not any(p.name == 'nvcc' for p in paths): raise SystemExit('configured nvcc missing')
    for module in ('hwloc', 'liburing', 'libavformat', 'libavcodec', 'libavutil', 'libswscale', 'libcurl'):
        version = subprocess.check_output(['pkg-config', '--modversion', module], text=True).strip()
        directory = subprocess.check_output(['pkg-config', '--variable=pcfiledir', module], text=True).strip()
        pc = pathlib.Path(directory) / (module + '.pc')
        if not pc.is_file(): raise SystemExit('missing package descriptor: ' + str(pc))
        paths.append(pc)
        with (root / 'package-versions.txt').open('a') as f: f.write(module + '=' + version + '\n')
    # A bounded toolkit descriptor, where present; no whole-toolkit walk.
    for p in list(paths):
        if p.name == 'nvcc':
            for name in ('version.json', 'version.txt'):
                candidate = p.resolve().parent.parent / name
                if candidate.is_file(): paths.append(candidate)
    save('configured-inputs.before.json', paths)
elif mode == 'outputs':
    save('build-files.json', (root / 'build').rglob('*'))
    paths = []
    for line in (root / 'ninja-deps.txt').read_text().splitlines():
        if line.startswith('    '):
            p = pathlib.Path(line.strip())
            paths.append(p if p.is_absolute() else root / 'build' / p)
    for line in (root / 'ninja-commands.txt').read_text().splitlines():
        for token in shlex.split(line):
            p = pathlib.Path(token)
            if not p.is_absolute(): p = root / 'build' / p
            if p.is_file(): paths.append(p)
    save('observed-inputs.postbuild.json', paths)
elif mode == 'runtime':
    paths = []; targets = [root / 'build/apps/ninfer-perplexity']
    targets += sorted((root / 'build/lib').glob('*.so*'))
    for i, target in enumerate(targets):
        r = subprocess.run(['ldd', str(target)], capture_output=True, text=True)
        (root / ('ldd-' + str(i) + '.txt')).write_text(str(target) + '\n' + r.stdout + r.stderr)
        (root / ('ldd-' + str(i) + '.exit')).write_text(str(r.returncode) + '\n')
        if r.returncode or 'not found' in r.stdout: raise SystemExit('unresolved runtime: ' + str(target))
        for line in r.stdout.splitlines():
            m = re.search(r'(?:=>\s+)?(/\S+)\s+\(', line)
            if m: paths.append(pathlib.Path(m[1]))
    save('runtime-libraries.json', paths)
elif mode == 'recheck':
    for name in ('source-files.json', 'source-archive.json', 'tool-inputs.before.json',
                 'configured-inputs.before.json', 'observed-inputs.postbuild.json',
                 'build-files.json', 'runtime-libraries.json'): check(name)
else: raise SystemExit('unknown inventory mode')
PY
}
inventory source
inventory tools
printf '%s\n' \
    'Scope: source/archive and selected tool/compiler/package files are hashed before use and rechecked.' \
    'Generated files, objects, archives, scorer, response files and build shared libraries are retained and hashed.' \
    'Ninja-reported headers and explicit command file inputs are hashed only AFTER compilation, then rechecked.' \
    'External gap: no pre-build hash for every system/CUDA header, implicit linker input, compiler subprocess or tool DSO.' \
    'Package versions/descriptors, compiler binaries and toolkit descriptors do not attest an entire installed toolchain.' \
    'No historical archive/link claims or complete hermetic toolchain attestation are made.' > "$ROOT/external-input-gaps.txt"
run_native() {
    PHASE=$1
    shift
    local rc=0
    printf '%q ' "$@" > "$ROOT/$PHASE.command"
    printf '\n' >> "$ROOT/$PHASE.command"
    setsid env -i "${BUILD_ENV[@]}" "$@" > "$ROOT/$PHASE.log" 2>&1 &
    CHILD=$!
    wait "$CHILD" || rc=$?
    CHILD=
    printf '%s\n' "$rc" > "$ROOT/$PHASE.exit"
    return "$rc"
}
# Explicit new binaryDir overrides the existing product preset; no current build
# or service output path is touched. Keep Ninja response files, verbose commands.
run_native configure cmake --preset rtx5090-release -S "$ROOT/src" -B "$ROOT/build" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
PHASE=configured-input-capture
inventory configured
run_native build cmake --build "$ROOT/build" --target ninfer-perplexity -- -j 20 -v -d keeprsp
PHASE=postcheck
POSTCHECK=1
test -x "$ROOT/build/apps/ninfer-perplexity"
test -s "$ROOT/build/src/runtime/libninfer_engine.a"
test -s "$ROOT/build/compile_commands.json"
env -i "${BUILD_ENV[@]}" ninja -C "$ROOT/build" -t deps > "$ROOT/ninja-deps.txt"
env -i "${BUILD_ENV[@]}" ninja -C "$ROOT/build" -t commands apps/ninfer-perplexity > "$ROOT/ninja-commands.txt"
env -i "${BUILD_ENV[@]}" ninja -C "$ROOT/build" -t query apps/ninfer-perplexity > "$ROOT/ninja-query.txt"
inventory outputs
BUILD_ENV+=("LD_LIBRARY_PATH=$ROOT/build/lib")
inventory runtime
inventory recheck > "$ROOT/input-recheck.log" 2>&1
git_ro rev-parse HEAD > "$ROOT/source-head.after"
git_ro status --porcelain=v1 --untracked-files=no > "$ROOT/source-status.after"
cmp "$ROOT/source-head.txt" "$ROOT/source-head.after"
cmp "$ROOT/source-status.before" "$ROOT/source-status.after"
git_ro diff --quiet HEAD --
POSTCHECK=0
printf 'NEW isolated comparator build captured; external-input-gaps.txt remains binding.\n'
