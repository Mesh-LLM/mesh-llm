#!/usr/bin/env bash
# Source-only: bash this.sh freeze ABS_REPO ABS_LIST NEW_ABS_FREEZE FULL_EXPECTED_HEAD
# Linux host: bash this.sh build ABS_FREEZE ABS_PTX NEW_ABS_BUILD ABS_EXISTING_TARGET
# Only freeze requires Git. No PTX compilation or historical v7/v8 attribution.
set -Eeuo pipefail
[[ $# == 5 ]] || { printf 'usage: %s freeze REPO LIST NEWFREEZE HEAD | build FREEZE PTX NEWBUILD TARGET\n' "$0" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
exec python3 - "$@" <<'PYPRODUCT'
import fcntl, hashlib, io, json, os, pathlib, platform, re, shutil, signal, stat, subprocess, sys, tarfile

STATS = 'crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/runner/stats.py'
EXTRA = 'crates/mesh-specialize/src/kernels/cuda/stream_forward/gdn_canonical_input.rs'
OWNED = ('crates/mesh-specialize/src/', 'crates/mesh-specialize/reference/', 'tools/xtask/src/')
FROZEN = ('source.tar', 'source-files.json', 'source-identity.json', 'reviewed-source-list.txt',
          'selected-status.txt', 'selected-diff.patch')

def need(ok, message):
    if not ok: raise ValueError(message)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def write_json(p, value):
    with p.open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')

def strict(p):
    def pairs(items):
        result = {}
        for k, v in items:
            need(k not in result, 'duplicate JSON field'); result[k] = v
        return result
    return json.loads(p.read_bytes(), object_pairs_hook=pairs)

def canonical(value, exists=True):
    p = pathlib.Path(value)
    need(p.is_absolute() and str(p) == value and '..' not in p.parts, 'noncanonical absolute path')
    resolved = p.resolve(strict=True) if exists else p.parent.resolve(strict=True) / p.name
    need(resolved == p, 'symlink path alias')
    if not exists: need(not p.exists() and not p.is_symlink(), 'output exists')
    return p

def allowed(name):
    p = pathlib.PurePosixPath(name)
    if not name or p.is_absolute() or str(p) != name or any(x in ('', '.', '..') for x in name.split('/')): return False
    if any(ord(c) < 32 or c == '\\' for c in name): return False
    if name == STATS: return True
    if p.parts[0].lower() in ('models', 'data'): return False
    if any(x.lower() in ('.git', '.omo', '.senpi', 'target', 'node_modules', '.deps', 'evidence', '.env') for x in p.parts): return False
    if p.suffix.lower() in ('.pem', '.key', '.ninfer', '.gguf', '.safetensors', '.ptx', '.cubin'): return False
    return (p.parts[0] in ('crates', 'tools') and (p.suffix == '.rs' or p.name == 'Cargo.toml') or
            p.parts[0] in ('scripts', 'just', '.cargo') or
            name in ('Cargo.toml', 'Cargo.lock', 'Justfile', 'VERSION', 'rust-toolchain', 'rust-toolchain.toml'))

def tree_digest(rows):
    return hashlib.sha256(''.join(r['sha256'] + '  ' + r['path'] + '\n' for r in rows
        if r['path'].endswith('.rs') and r['path'].startswith(OWNED)).encode()).hexdigest()

def verify_freeze(frozen, destination=None):
    sums = strict(frozen / 'FREEZE-checksums.json')
    need(type(sums) is dict and set(sums) == set(FROZEN), 'freeze checksum membership')
    for name in FROZEN:
        p = frozen / name
        need(p.is_file() and not p.is_symlink() and re.fullmatch('[0-9a-f]{64}', sums[name]) and sha(p) == sums[name], 'freeze checksum: ' + name)
    rows = strict(frozen / 'source-files.json'); identity = strict(frozen / 'source-identity.json')
    need(type(rows) is list and rows, 'empty source listing')
    names = [r['path'] for r in rows]
    need(names == sorted(set(names)) and STATS in names, 'source listing membership/order/stats')
    need((frozen / 'reviewed-source-list.txt').read_text() == ''.join(n + '\n' for n in names), 'reviewed list differs')
    for r in rows:
        need(set(r) == {'path', 'sha256', 'mode', 'tracked', 'dirty_bytes'}, 'row schema')
        need(allowed(r['path']) and re.fullmatch('[0-9a-f]{64}', r['sha256']), 'unsafe listing path/hash')
        need(type(r['mode']) is int and 0 <= r['mode'] <= 0o777 and type(r['tracked']) is bool and type(r['dirty_bytes']) is bool, 'row mode/flags')
        need(r['tracked'] or r['path'] == EXTRA, 'unapproved untracked source')
    need(identity['schema'] == 'new-current-product-source-v1' and identity['historical_v7_v8_build_claim'] is False, 'source identity schema')
    need(re.fullmatch('[0-9a-f]{40}', identity['base_revision']) and identity['source_revision'] == identity['base_revision'], 'base revision')
    need(identity['selected_listing_sha256'] == sha(frozen / 'source-files.json') and
         identity['source_archive_sha256'] == sha(frozen / 'source.tar') and
         identity['source_tree_sha256'] == tree_digest(rows) and
         identity['dirty_selected_bytes'] == any(r['dirty_bytes'] for r in rows), 'source identity mismatch')
    # Validate ALL members before extraction. Regular files only, no implicit
    # directories, aliases, links, devices, duplicate entries or unlisted bytes.
    with tarfile.open(frozen / 'source.tar', 'r:') as archive:
        members = archive.getmembers()
        need([m.name for m in members] == names, 'archive exact member listing')
        for m, r in zip(members, rows):
            need(m.isfile() and allowed(m.name) and m.mode == r['mode'], 'archive type/path/mode')
            h = hashlib.sha256()
            with archive.extractfile(m) as f:
                for b in iter(lambda: f.read(1048576), b''): h.update(b)
            need(h.hexdigest() == r['sha256'], 'archive file hash')
        if destination is not None:
            destination.mkdir()
            for m in members:
                p = destination / m.name; p.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(m) as f, p.open('xb') as out: shutil.copyfileobj(f, out)
                p.chmod(m.mode)
    return rows, identity

def check_tree(tree, rows):
    actual = {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file() or p.is_symlink()}
    need(actual == {r['path'] for r in rows}, 'snapshot file membership changed')
    for r in rows:
        p = tree / r['path']
        need(not p.is_symlink() and p.is_file() and stat.S_IMODE(p.stat().st_mode) == r['mode'] and sha(p) == r['sha256'], 'source changed: ' + r['path'])

def freeze(repo, listing, root, base):
    need(re.fullmatch('[0-9a-f]{40}', base), 'full expected HEAD required')
    need(not root.is_relative_to(repo), 'freeze root inside repo')
    env = dict(os.environ, GIT_MASTER='1', GIT_OPTIONAL_LOCKS='0')
    def git(*args): return subprocess.check_output(['git', '-C', str(repo), *args], env=env)
    need(git('rev-parse', '--show-toplevel').decode().strip() == str(repo), 'repo root')
    need(git('rev-parse', 'HEAD').decode().strip() == base, 'HEAD differs')
    tracked = set(git('ls-files', '-z').decode().rstrip('\0').split('\0'))
    need(not any(line.startswith(b'160000 ') for line in git('ls-files', '--stage').splitlines()), 'gitlinks unsupported')
    raw_list = listing.read_bytes(); names = raw_list.decode('utf-8').splitlines()
    need(names and len(names) == len(set(names)) and all(allowed(n) for n in names), 'malformed/unsafe source list')
    required = {n for n in tracked if allowed(n)}
    required |= {'Cargo.toml', 'Cargo.lock', 'Justfile', '.cargo/config.toml', STATS, 'just/build.just', 'just/specialize.just',
                 'scripts/cargo-linker', 'scripts/cargo-linker-linux-x86_64', 'scripts/lib/lld.sh', 'scripts/lib/macos-deployment-target.txt'}
    need(required <= set(names), 'missing required source/stats: ' + repr(sorted(required - set(names))))
    rows = []
    for name in sorted(names):
        need(name in tracked or name == EXTRA, 'only approved untracked GDN module is permitted')
        p = repo / name
        need(p.is_file() and not p.is_symlink() and p.resolve() == p, 'nonregular/aliased source')
        digest = sha(p); mode = stat.S_IMODE(p.stat().st_mode)
        dirty = name not in tracked
        if name in tracked:
            head = subprocess.run(['git', '-C', str(repo), 'show', base + ':' + name], env=env, capture_output=True)
            dirty = head.returncode != 0 or hashlib.sha256(head.stdout).hexdigest() != digest
        need(not dirty or name.startswith(OWNED), 'commit selected non-owned change before freeze: ' + name)
        rows.append(dict(path=name, sha256=digest, mode=mode, tracked=name in tracked, dirty_bytes=dirty))
    root.mkdir()
    # No metadata or code generation: bytes are read directly from reviewed paths.
    with tarfile.open(root / 'source.tar', 'x') as archive:
        for r in rows: archive.add(repo / r['path'], arcname=r['path'], recursive=False)
    write_json(root / 'source-files.json', rows)
    (root / 'reviewed-source-list.txt').write_text(''.join(r['path'] + '\n' for r in rows))
    (root / 'selected-status.txt').write_bytes(git('status', '--porcelain=v1', '--untracked-files=all', '--', *names))
    (root / 'selected-diff.patch').write_bytes(git('diff', '--binary', base, '--', *names))
    identity = dict(schema='new-current-product-source-v1', base_revision=base, source_revision=base,
        dirty_selected_bytes=any(r['dirty_bytes'] for r in rows), selected_listing_sha256=sha(root / 'source-files.json'),
        source_tree_sha256=tree_digest(rows), source_archive_sha256=sha(root / 'source.tar'), historical_v7_v8_build_claim=False)
    write_json(root / 'source-identity.json', identity)
    write_json(root / 'FREEZE-checksums.json', {n: sha(root / n) for n in FROZEN})
    verify_freeze(root)
    need(listing.read_bytes() == raw_list and git('rev-parse', 'HEAD').decode().strip() == base, 'freeze inputs changed')
    for r in rows:
        p = repo / r['path']
        need(not p.is_symlink() and sha(p) == r['sha256'] and stat.S_IMODE(p.stat().st_mode) == r['mode'], 'workspace changed while freezing')
    print('SOURCE_FREEZE_DONE root=' + str(root) + ' checksum_receipt_sha256=' + sha(root / 'FREEZE-checksums.json'))

def build(frozen, ptx, root, target):
    need(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Linux x86_64 build only')
    need(target.is_dir() and ptx.is_file(), 'existing target and supplied PTX required')
    need(not root.is_relative_to(frozen) and not frozen.is_relative_to(root) and
         not root.is_relative_to(target) and not target.is_relative_to(root), 'overlapping roots')
    for name in ('just', 'cargo', 'rustc', 'sccache', 'cc', 'ldd'): need(shutil.which(name), 'missing tool: ' + name)
    lock = open('/tmp/mesh-specialize-build.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows, identity = verify_freeze(frozen)
    root.mkdir(); phase = 'preflight'; post = 'not_run'; child = None
    def handle(sig, frame):
        for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, signal.SIG_IGN)
        if child is not None:
            try: os.killpg(child.pid, sig)
            except ProcessLookupError: pass
            native = child.wait(); (root / (phase + '.exit')).write_text(str(native if native >= 0 else 128 - native) + '\n')
        (root / 'wrapper.signal').write_text(str(sig) + '\n')
        raise SystemExit(128 + sig)
    for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, handle)
    rc = 1
    try:
        for n in ('product', 'tmp', 'home', 'cache', 'node-cache', 'bun-cache', 'sccache', 'freeze-provenance'): (root / n).mkdir()
        verify_freeze(frozen, root / 'src'); check_tree(root / 'src', rows)
        for n in (*FROZEN, 'FREEZE-checksums.json'): shutil.copyfile(frozen / n, root / 'freeze-provenance' / n)
        frozen_receipt = sha(frozen / 'FREEZE-checksums.json'); ptx_hash = sha(ptx)
        env = dict(PATH=os.environ['PATH'], HOME=str(root / 'home'), LC_ALL='C', PYTHONDONTWRITEBYTECODE='1',
            TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'), NODE_COMPILE_CACHE=str(root / 'node-cache'),
            BUN_RUNTIME_TRANSPILER_CACHE_PATH=str(root / 'bun-cache'), SCCACHE_DIR=str(root / 'sccache'), RUSTC_WRAPPER='',
            MESH_LLM_LINKER_PROBE_CACHE_DIR=str(root / 'cache/linker-probes'),
            CARGO_HOME=str(pathlib.Path(os.environ.get('CARGO_HOME', pathlib.Path.home() / '.cargo')).resolve(strict=True)),
            CARGO_TARGET_DIR=str(target), CARGO_NET_OFFLINE='true', CARGO_INCREMENTAL='0')
        for n in ('RUSTC', 'CC', 'CXX'):
            if n in os.environ: env[n] = os.environ[n]
        (root / 'build-environment.allowlist').write_text(''.join(k + '=' + v + '\n' for k, v in sorted(env.items())))
        tools = []
        for name in ('just', 'cargo', 'rustc', 'sccache', 'cc'):
            selected = env.get('RUSTC', name) if name == 'rustc' else name
            located = shutil.which(selected, path=env['PATH'])
            need(located is not None, 'missing selected tool: ' + selected)
            p = pathlib.Path(located); resolved = p.resolve(strict=True)
            tools.append(dict(path=str(p), resolved=str(resolved), sha256=sha(resolved)))
            r = subprocess.run([str(p), '--version'] + (['--verbose'] if name in ('rustc', 'cargo') else []),
                               env=env, cwd=root / 'src', capture_output=True)
            (root / (name + '-version.txt')).write_bytes(r.stdout + r.stderr); need(r.returncode == 0, 'tool version')
            if name == 'rustc':
                sysroot = subprocess.check_output([str(p), '--print', 'sysroot'], env=env, cwd=root / 'src', text=True).strip()
                need(pathlib.Path(sysroot).is_absolute() and pathlib.Path(sysroot).is_dir(), 'invalid rustc sysroot')
                (root / 'rustc-sysroot.txt').write_text(sysroot + '\n')
        write_json(root / 'tool-inputs.json', tools)
        for phase, argv in (('cargo-metadata', ['cargo', 'metadata', '--locked', '--offline', '--format-version', '1']),
                            ('build', ['just', 'specialize-tools-build'])):
            write_json(root / (phase + '.argv.json'), argv)
            with (root / (phase + '.log')).open('xb') as log:
                child = subprocess.Popen(argv, cwd=root / 'src', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                native = child.wait(); child = None
            status = native if native >= 0 else 128 - native
            (root / (phase + '.exit')).write_text(str(status) + '\n')
            if status: raise SystemExit(status)
        phase = 'postcheck'; post = '1'
        check_tree(root / 'src', rows); verify_freeze(frozen)
        need(sha(frozen / 'FREEZE-checksums.json') == frozen_receipt and sha(ptx) == ptx_hash, 'freeze/PTX changed')
        for r in tools:
            p = pathlib.Path(r['path'])
            need(str(p.resolve(strict=True)) == r['resolved'] and sha(p) == r['sha256'], 'tool changed')
        metadata = strict(root / 'cargo-metadata.log')
        for p in metadata['packages']:
            if p['source'] is None: need(pathlib.Path(p['manifest_path']).resolve().is_relative_to(root / 'src'), 'external local package')
        exe = target / 'release/xtask'; need(exe.is_file() and os.access(exe, os.X_OK), 'missing built xtask')
        shutil.copy2(exe, root / 'product/xtask'); shutil.copy2(ptx, root / 'product/probes.ptx')
        need(sha(exe) == sha(root / 'product/xtask') and sha(root / 'product/probes.ptx') == ptx_hash, 'product copy mismatch')
        identity.update(executable_sha256=sha(exe), ptx_sha256=ptx_hash, ptx_input=str(ptx),
            freeze_checksum_receipt_sha256=frozen_receipt, product_root=str(root / 'product'), build_target_directory=str(target),
            host_build='just specialize-tools-build', ptx_build='NOT_RUN: supplied existing PTX',
            external_gaps=['PTX original source/build linkage requires separate authentication', 'existing Cargo target/registry caches reused',
                           'full registry/toolchain/linker/system bytes are not hermetically attested'])
        write_json(root / 'product/build-identity.json', identity)
        write_json(root / 'source-recheck.json', dict(passed=True, files=len(rows), source_tree_sha256=identity['source_tree_sha256']))
        post = '0'; rc = 0
    except SystemExit as e:
        rc = e.code; raise
    finally:
        for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, signal.SIG_DFL)
        (root / 'postcheck.exit').write_text(post + '\n'); (root / 'wrapper.exit').write_text(str(rc) + '\n')
        if rc == 0:
            with (root / 'product/SHA256SUMS').open('x') as out:
                for p in sorted(root.rglob('*')):
                    rel = p.relative_to(root)
                    if p.is_file() and rel.parts[0] not in ('tmp', 'home', 'cache', 'node-cache', 'bun-cache', 'sccache', 'src') and p != root / 'product/SHA256SUMS':
                        out.write(sha(p) + '  ' + str(p) + '\n')
        print('RETAINED_PRODUCT_ROOT=' + str(root) + ' wrapper_exit=' + str(rc))

if __name__ == '__main__':
    try:
        mode, a, b, c, d = sys.argv[1:]
        if mode == 'freeze': freeze(canonical(a), canonical(b), canonical(c, False), d)
        elif mode == 'build': build(canonical(a), canonical(b), canonical(c, False), canonical(d))
        else: raise ValueError('expected freeze or build')
    except (ValueError, OSError, subprocess.SubprocessError, KeyError, TypeError, tarfile.TarError) as e:
        print('PRODUCT_FREEZE_REJECTED: ' + str(e), file=sys.stderr); sys.exit(2)
PYPRODUCT
