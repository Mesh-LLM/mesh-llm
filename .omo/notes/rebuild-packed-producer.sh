#!/usr/bin/env bash
# Parent CPU build slot only; no GPU or host tools build.
# bash this.sh ABS_AUTH_ARCHIVE ABS_REVIEWED_PRODUCER NEW_ABS_ROOT ABS_EXPECTED_CANDIDATE_PTX
# Original script must remain at ARCHIVE_PARENT/inputs/attention-sliced-build.sh.
# New receipts only. Failed/mismatching roots are retained, never historical exits.
set -Eeuo pipefail
[[ $# == 4 ]] || { printf 'usage: %s ABS_AUTH_ARCHIVE ABS_REVIEWED_PRODUCER NEW_ABS_ROOT ABS_EXPECTED_CANDIDATE_PTX\n' "$0" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
REBUILD_SCRIPT=$(realpath -e "${BASH_SOURCE[0]}")
export REBUILD_SCRIPT
exec python3 - "$@" <<'PYPTX'
import fcntl, hashlib, json, os, pathlib, platform, shutil, signal, subprocess, sys, tarfile

ARCHIVE_SHA = 'd056c6432f7dba427c56d1c9bdb973d6b36176f6f88fa36e4edb7ef0ba8230e0'
PTX_SHA = '7dee5e4256eec66b0b1ed4013cb900272ffd9d0a80ad1a3628d4fbc03184d1dd'
PRODUCER_SHA = '48d5879d0e4a2c927e8de0bac802c8be01eabedb21bd1a6b5a7d9d35f8535ebc'
PRODUCER = 'crates/mesh-specialize/kernels/nvptx/fp8_gemm_tail_producer.rs'
SCRIPT_SHA = 'a11681649ee9815e4c9756e519bbeb980eec72e2773d4ea0c01f4cec7a1215aa'
TC = pathlib.Path('/home/ndizazzo/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu')
DEVICE = 'crates/mesh-specialize/kernels/nvptx/'
TRANSFORM = r'''
$a = s/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g;
$b = s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g;
$c = s/(\.entry nvfp4_a4_swiglu_prefill_t128ldm_r128_w16\([^)]*\))/$1\n.maxntid 512, 1, 1\n.maxnreg 128/g;
die "missing launch-bound transformation entry\n" unless $a && $b && $c;
'''

def need(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def canonical(value, new=False):
    p = pathlib.Path(value)
    need(p.is_absolute() and str(p) == value and '..' not in p.parts, 'canonical absolute path required')
    need((p.parent.resolve(strict=True) / p.name if new else p.resolve(strict=True)) == p, 'path alias')
    if new: need(not p.exists() and not p.is_symlink(), 'output exists')
    return p

def write_json(p, value):
    with p.open('x') as f: json.dump(value, f, indent=2); f.write('\n')

def extract(archive, tree):
    rows = []
    with tarfile.open(archive, 'r:') as source:
        members = source.getmembers(); names = set()
        for m in members:
            name = m.name.rstrip('/') if m.isdir() else m.name
            p = pathlib.PurePosixPath(name)
            need(name and not p.is_absolute() and str(p) == name and '..' not in p.parts and name not in names, 'unsafe/duplicate archive member')
            names.add(name)
            need(m.isfile() or m.isdir() or m.issym(), 'unsupported archive type')
            if m.issym():
                need(not pathlib.PurePosixPath(m.linkname).is_absolute(), 'absolute symlink')
                need((tree / name).parent.joinpath(m.linkname).resolve().is_relative_to(tree), 'escaping symlink')
        links = {m.name for m in members if m.issym()}
        for m in members:
            need(not any(str(p) in links for p in pathlib.PurePosixPath(m.name).parents), 'archive symlink ancestor')
        tree.mkdir()
        for m in members:
            p = tree / m.name
            if m.isdir(): p.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                p.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(m) as f, p.open('xb') as out: shutil.copyfileobj(f, out)
                p.chmod(m.mode & 0o777)
                rows.append(dict(path=m.name, sha256=sha(p), mode=m.mode & 0o777))
        for m in members:
            if m.issym():
                p = tree / m.name; p.parent.mkdir(parents=True, exist_ok=True); p.symlink_to(m.linkname)
                rows.append(dict(path=m.name, symlink=m.linkname))
    device = [r for r in rows if r['path'].startswith(DEVICE)]
    need(len(device) == 227 and any(r['path'] == DEVICE + 'Cargo.lock' for r in device), 'expected original 227 device files including lock')
    return sorted(rows, key=lambda r: r['path'])

def check_source(tree, rows):
    need({p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file() or p.is_symlink()} == {r['path'] for r in rows}, 'source membership changed')
    for r in rows:
        p = tree / r['path']
        if 'symlink' in r: need(p.is_symlink() and os.readlink(p) == r['symlink'], 'symlink changed')
        else: need(not p.is_symlink() and p.stat().st_mode & 0o777 == r['mode'] and sha(p) == r['sha256'], 'source changed: ' + r['path'])

def main():
    archive = canonical(sys.argv[1]); producer = canonical(sys.argv[2]); root = canonical(sys.argv[3], True); expected = canonical(sys.argv[4])
    need(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Linux x86_64 required')
    need(all(not p.is_relative_to(root) for p in (archive, producer, expected)), 'inputs must be outside new output root')
    original = archive.parent / 'inputs/attention-sliced-build.sh'
    need(not original.resolve(strict=True).is_relative_to(root), 'original script must be outside new output root')
    need(sha(archive) == ARCHIVE_SHA and sha(producer) == PRODUCER_SHA and sha(expected) == PTX_SHA and sha(original) == SCRIPT_SHA, 'archive/producer/PTX/original script identity')
    rebuild_script = pathlib.Path(os.environ['REBUILD_SCRIPT'])
    need(not rebuild_script.is_relative_to(root), 'rebuild script must be outside new output root')
    preflight_hashes = {p: sha(p) for p in (archive, producer, expected, original, rebuild_script)}
    for tool in ('just', 'sccache', 'perl', 'cc'): need(shutil.which(tool), 'missing tool: ' + tool)
    for tool in ('rustc', 'cargo'): need(os.access(TC / 'bin' / tool, os.X_OK), 'missing pinned nightly ' + tool)
    lock = open('/tmp/mesh-specialize-build.lock', 'a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root.mkdir(); child = None; phase = 'preflight'; rc = 1; post = 'not_run'
    def handle(sig, frame):
        nonlocal rc
        for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, signal.SIG_IGN)
        if child is not None:
            try: os.killpg(child.pid, sig)
            except ProcessLookupError: pass
            n = child.wait(); (root / (phase + '.exit')).write_text(str(n if n >= 0 else 128 - n) + '\n')
        rc = 128 + sig
        (root / 'wrapper.signal').write_text(str(sig) + '\n'); raise SystemExit(rc)
    for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, handle)
    try:
        for name in ('tmp', 'home', 'cache', 'node-cache', 'bun-cache', 'sccache', 'cargo-home', 'linker-probes'): (root / name).mkdir()
        env = dict(PATH=str(TC / 'bin') + ':' + os.environ['PATH'], HOME=str(root / 'home'), LC_ALL='C', PYTHONDONTWRITEBYTECODE='1',
            RUSTUP_TOOLCHAIN='nightly-2026-09-25', RUSTC=str(TC / 'bin/rustc'), RUSTC_WRAPPER='', RUSTFLAGS='-Ctarget-cpu=sm_120a',
            TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'), CARGO_TARGET_DIR=str(root / 'target'),
            CARGO_HOME='/home/ndizazzo/.cargo', CARGO_NET_OFFLINE='true', SCCACHE_DISABLE='1', SCCACHE_DIR=str(root / 'sccache'),
            NODE_COMPILE_CACHE=str(root / 'node-cache'), BUN_RUNTIME_TRANSPILER_CACHE_PATH=str(root / 'bun-cache'),
            MESH_LLM_LINKER_PROBE_CACHE_DIR=str(root / 'linker-probes'))
        (root / 'environment.allowlist').write_text(''.join(k + '=' + v + '\n' for k, v in sorted(env.items())))
        write_json(root / 'preflight-inputs.json', [dict(path=str(p), sha256=h) for p, h in sorted(preflight_hashes.items())])
        rows = extract(archive, root / 'src'); write_json(root / 'source-files.archive.json', rows)
        target_producer = root / 'src' / PRODUCER
        need(target_producer.is_file() and not target_producer.is_symlink(), 'archive producer must be a regular file')
        check_source(root / 'src', rows)
        archive_row = next((r for r in rows if r['path'] == PRODUCER), None)
        need(archive_row is not None and 'mode' in archive_row, 'archive producer record missing')
        # Replace only this owned inode; avoid following a hard link to another archive input.
        mode = archive_row['mode']
        target_producer.unlink()
        with producer.open('rb') as source, target_producer.open('xb') as target:
            shutil.copyfileobj(source, target)
        target_producer.chmod(mode)
        need(target_producer.stat().st_mode & 0o777 == mode and sha(target_producer) == PRODUCER_SHA,
             'producer replacement or mode mismatch')
        rows = [dict(r, sha256=PRODUCER_SHA) if r['path'] == PRODUCER else r for r in rows]
        check_source(root / 'src', rows)
        write_json(root / 'source-files.before.json', rows)
        required = (DEVICE + 'Cargo.toml', DEVICE + 'Cargo.lock', 'Cargo.lock', '.cargo/config.toml', 'Justfile', 'just/build.just', 'just/specialize.just', 'scripts/cargo-linker', 'scripts/lib/lld.sh')
        need(all((root / 'src' / n).is_file() for n in required), 'missing original build/configuration inputs')
        shutil.copyfile(original, root / 'original-attention-sliced-build.sh')
        # Restrict compiler/system inventory to actual tools, Rust compiler DSOs
        # and build-std source; do not recursively enumerate complete toolkits.
        external = {archive, producer, expected, original, pathlib.Path(os.environ['REBUILD_SCRIPT']).resolve(strict=True), TC / 'bin/rustc', TC / 'bin/cargo'}
        external |= {pathlib.Path(shutil.which(n)).resolve() for n in ('just', 'sccache', 'perl', 'cc')}
        external |= set((TC / 'lib').glob('*.so*'))
        library = TC / 'lib/rustlib/src/rust/library'
        need((library / 'core/Cargo.toml').is_file() and (library / 'compiler-builtins/compiler-builtins/Cargo.toml').is_file(), 'pinned core/compiler-builtins source required')
        for folder in ('core', 'compiler-builtins'):
            external |= {p for p in (library / folder).rglob('*') if p.is_file()}
        external |= {p for p in library.glob('Cargo.*') if p.is_file()}
        registry = pathlib.Path(env['CARGO_HOME']) / 'registry'
        for folder in ('src', 'cache', 'index'):
            external |= {p for p in (registry / folder).rglob('*') if p.is_file() and
                         ('rustc-literal-escaper' in str(p) or p.name == 'config.json')}
        inputs = [dict(path=str(p), resolved=str(p.resolve(strict=True)), sha256=sha(p)) for p in sorted(external)]
        write_json(root / 'external-inputs.before.json', inputs)
        for name in ('rustc', 'cargo'):
            r = subprocess.run([str(TC / 'bin' / name), '--version', '--verbose'], env=env, cwd=root / 'src', capture_output=True)
            (root / (name + '-version.txt')).write_bytes(r.stdout + r.stderr); need(r.returncode == 0, 'pinned compiler version probe')
        sysroot = subprocess.check_output([str(TC / 'bin/rustc'), '--print', 'sysroot'], env=env, cwd=root / 'src', text=True).strip()
        need(pathlib.Path(sysroot).resolve() == TC.resolve(), 'unexpected compiler sysroot')
        (root / 'rustc-sysroot.txt').write_text(sysroot + '\n')
        argv = ['just', 'with-lld', str(TC / 'bin/cargo'), 'build', '--manifest-path', DEVICE + 'Cargo.toml',
                '--target', 'nvptx64-nvidia-cuda', '-Zbuild-std=core', '--release', '--target-dir', str(root / 'target')]
        write_json(root / 'build.argv.json', argv); phase = 'build'
        with (root / 'build.log').open('xb') as log:
            child = subprocess.Popen(argv, cwd=root / 'src', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            native = child.wait(); child = None
        status = native if native >= 0 else 128 - native
        (root / 'build.exit').write_text(str(status) + '\n')
        if status: raise SystemExit(status)
        phase = 'transform'
        raw = root / 'target/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx'
        need(raw.is_file(), 'compiler PTX missing'); shutil.copyfile(raw, root / 'raw-compiler.ptx')
        shutil.copyfile(raw, root / 'probes.ptx')
        (root / 'transform.pl').write_text(TRANSFORM)
        argv = ['perl', '-0pi', '-e', TRANSFORM, str(root / 'probes.ptx')]
        write_json(root / 'transform.argv.json', argv)
        with (root / 'transform.log').open('xb') as log:
            child = subprocess.Popen(argv, cwd=root / 'src', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            native = child.wait(); child = None
        status = native if native >= 0 else 128 - native
        (root / 'transform.exit').write_text(str(status) + '\n')
        if status: raise SystemExit(status)
        phase = 'postcheck'; post = '1'
        check_source(root / 'src', rows)
        for r in inputs:
            p = pathlib.Path(r['path']); need(str(p.resolve(strict=True)) == r['resolved'] and sha(p) == r['sha256'], 'external input changed')
        for p, digest in preflight_hashes.items(): need(sha(p) == digest, 'preflight input changed: ' + str(p))
        write_json(root / 'source-files.after.json', rows)
        produced = sha(root / 'probes.ptx'); matches = produced == PTX_SHA and (root / 'probes.ptx').read_bytes() == expected.read_bytes()
        (root / 'comparison.exit').write_text('0\n' if matches else '1\n')
        write_json(root / 'manifest.json', dict(schema='fresh-packed-producer-ptx-rebuild-v1', archive_sha256=ARCHIVE_SHA,
            producer_path=PRODUCER, reviewed_producer_sha256=PRODUCER_SHA, archive_producer_sha256=archive_row['sha256'],
            original_script_sha256=SCRIPT_SHA, raw_ptx_sha256=sha(root / 'raw-compiler.ptx'), transformed_ptx_sha256=produced,
            expected_ptx_sha256=PTX_SHA, byte_equal=matches, historical_exit_claim=False,
            gaps=['fresh candidate execution only; no historical completion or GPU correctness claim', 'complete linker/system/compiler support inputs not hermetically attested'],
            cache_policy='existing offline Cargo registry reused; selected build-std dependency cache files hashed; no network fetch or complete registry attestation'))
        post = '0'
        if not matches: raise SystemExit(1)
        rc = 0
    except SystemExit as e:
        rc = e.code; raise
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, tarfile.TarError):
        rc = 2
        raise
    finally:
        for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, signal.SIG_DFL)
        (root / 'postcheck.exit').write_text(post + '\n'); (root / 'wrapper.exit').write_text(str(rc) + '\n')
        with (root / 'SHA256SUMS').open('x') as out:
            for p in sorted(root.rglob('*')):
                rel = p.relative_to(root)
                if p.is_file() and rel.parts[0] not in ('src', 'target', 'tmp', 'home', 'cache', 'node-cache', 'bun-cache', 'sccache', 'cargo-home', 'linker-probes') and rel.name != 'SHA256SUMS':
                    out.write(sha(p) + '  ' + str(rel) + '\n')
        print('FRESH_PTX_ROOT=' + str(root) + ' wrapper_exit=' + str(rc))

if __name__ == '__main__':
    try: main()
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, tarfile.TarError) as e:
        print('PTX_REBUILD_REJECTED: ' + str(e), file=sys.stderr); sys.exit(2)
PYPTX
