"""Recheck pinned separate host/PTX capture; never execute a builder or compiler.

External review authenticates the original BEFORE capture. Hashes alone do not
establish contemporaneity, authorship, native safety or a hermetic OS claim.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile

SCHEMA = 'coherent-separate-product-v1'
PINS = dict(
    archive='3d9d01b8a07d1f4f40d9871cdaa85646ade6a3d243ae9bb3e03214411cb0391a',
    host='e637d1d8e25c2b659f630c79ba66f7bfa4d85444d2db0001c326f4b93d85edca',
    ptx='90182bee141afdd787fa4a583b2236b4d33196b6f1aed4c95438aca2de896e1b',
    raw='e0a40eaafd9f8af5498252e2aa2a05a3dbfa22f80ac6596c7d416245191f9381',
    product='84532980bc08ea515b47c33779a2308cfef030c88be83ec9def8d2a2803367e2',
    attestation='89f599da881338870e5651972bbaedbbc21b832938256654dafe8251d0121bf7',
    closure='fc5bb242f1729fd50606e70cdca97ef257a309c1d40eda32c9bdd4981018275d',
    inventory='ef42292fa79eef571c9078e7aa766b6e04dcfc1f0bf98f2120e6be4d68968cf1',
    builder='11ef14b0e3e8f1948c5a80ddf3fc947be277a1ca86bec9e57d07077b26aed180')
COUNTS = dict(source=3533, commands=159, depfiles=5, consumed=748)
HOST_GATES = ('fmt', 'check', 'tests', 'clippy', 'fmt-xtask', 'check-xtask',
              'tests-xtask', 'clippy-xtask', 'build', 'postcheck', 'wrapper')
PREFIXES = ('crates/mesh-specialize/src/', 'crates/mesh-specialize/reference/', 'tools/xtask/src/')
DEVICE = 'crates/mesh-specialize/kernels/nvptx/'
TC = '/home/ndizazzo/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu'
EXCLUDED = {'src', 'target', 'tmp', 'home', 'cache', 'node-cache', 'bun-cache',
            'sccache', 'linker-probes'}


class Reader:
    def __init__(self, tracked, checker, absolute):
        self.t, self.c, self.absolute = tracked, checker, absolute
        self.metadata, self.trees, self.depfiles, self.absent = {}, {}, {}, set()

    def file(self, path, expected=None):
        path = self.absolute(str(path))
        ref = self.t.ref(path)
        if expected is not None:
            self.c.require(ref['sha256'] == expected, 'coherent input hash: ' + str(path))
        self.record(path)
        return path

    def record(self, path):
        # External inventories retain loader/tool aliases and their targets.
        path = Path(path)
        self.c.require(path.is_absolute() and path.is_file(), 'regular absolute input')
        resolved = path.resolve(strict=True)
        info = path.stat()
        row = dict(path=str(path), resolved=str(resolved),
                   symlink=os.readlink(path) if path.is_symlink() else None,
                   mode=stat.S_IMODE(info.st_mode), bytes=info.st_size,
                   sha256=self.t.ref(resolved)['sha256'])
        self.c.require(str(path) not in self.metadata or self.metadata[str(path)] == row,
                       'input metadata changed: ' + str(path))
        self.metadata[str(path)] = row
        return row

    def json(self, path):
        return self.t.load(self.file(path))

    def text(self, path):
        return self.file(path).read_text()

    def no_signal(self, root):
        path = root / 'wrapper.signal'
        self.c.require(not path.exists() and not path.is_symlink(), 'signalled original build')
        self.absent.add(path)

    def zero(self, path):
        self.c.require(self.file(path).read_bytes() in (b'0', b'0\n'), 'nonzero original status')

    def sums(self, path, root=None):
        result = {}
        for line in self.text(path).splitlines():
            match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
            self.c.require(match is not None, 'checksum line')
            member = Path(match[2]) if root is None else root / safe_name(match[2], self.c)
            self.c.require(str(member) not in result, 'duplicate checksum member')
            self.file(member, match[1]); result[str(member)] = match[1]
        self.c.require(result, 'empty checksum manifest')
        return result

    def snapshot(self, root, excluded=()):
        self.absolute(str(root))
        self.c.require(root.is_dir(), 'missing input directory')
        rows = []
        for parent, directories, files in os.walk(root, followlinks=False):
            directory = Path(parent)
            if directory == root:
                directories[:] = [name for name in directories if name not in excluded]
            self.c.require(not directory.is_symlink() and
                           all(not (directory / name).is_symlink() for name in directories),
                           'input directory alias')
            rows.append(dict(path=directory.relative_to(root).as_posix(), kind='directory',
                             mode=stat.S_IMODE(directory.stat().st_mode)))
            for name in files:
                path = directory / name
                self.c.require(not path.is_symlink() and stat.S_ISREG(path.stat().st_mode), 'input special file')
                row = self.record(path)
                rows.append(dict(path=path.relative_to(root).as_posix(), kind='file',
                                 mode=row['mode'], bytes=row['bytes'], sha256=row['sha256']))
        rows.sort(key=lambda row: row['path'])
        key = (root, tuple(sorted(excluded)))
        self.c.require(key not in self.trees or self.trees[key] == rows, 'tree membership changed')
        self.trees[key] = rows
        return rows

    def finish(self):
        for path, row in list(self.metadata.items()):
            self.c.require(self.record(Path(path)) == row, 'changed consumed file')
        for (root, excluded), rows in list(self.trees.items()):
            self.c.require(self.snapshot(root, excluded) == rows, 'changed input tree')
        for root, paths in self.depfiles.items():
            self.c.require({str(p) for p in root.rglob('*.d')} == paths, 'compiler depfile membership changed')
        for path in self.absent:
            self.c.require(not path.exists() and not path.is_symlink(), 'late build signal')


def safe_name(text, c):
    text = text.removeprefix('./').rstrip('/')
    if text in ('', '.'):
        return '.'
    path = PurePosixPath(text)
    c.require(not path.is_absolute() and str(path) == text and '..' not in path.parts and
              '\\' not in text and not any(ord(ch) < 32 for ch in text), 'unsafe relative member')
    return text


def archive_rows(path, reader):
    c = reader.c
    rows, seen = [], set()
    try:
        with tarfile.open(reader.file(path), 'r:*') as archive:
            for member in archive:
                c.require(member.isfile() or member.isdir(), 'archive special member')
                name = safe_name(member.name, c)
                c.require(name not in seen and not member.mode & 0o7000 and
                          name.split('/')[0] not in ('target', '.git'), 'archive duplicate/generated member')
                seen.add(name)
                row = dict(path=name, kind='directory' if member.isdir() else 'file', mode=member.mode)
                if member.isfile():
                    with archive.extractfile(member) as source:
                        digest = hashlib.sha256()
                        for block in iter(lambda: source.read(1048576), b''):
                            digest.update(block)
                    row.update(bytes=member.size, sha256=digest.hexdigest())
                rows.append(row)
    except tarfile.TarError as error:
        raise ValueError('invalid coherent archive') from error
    c.require(any(row['path'] == '.' and row['kind'] == 'directory' for row in rows), 'archive root')
    c.require(sum(row['kind'] == 'file' for row in rows) == COUNTS['source'], 'archive file count')
    return sorted(rows, key=lambda row: row['path'])


def host_binding(root, archive, source_archive, reader):
    c = reader.c
    reader.no_signal(root)
    for phase in HOST_GATES:
        reader.zero(root / (phase + '.exit'))
    before, after = root / 'source-before.sha256', root / 'source-after.sha256'
    c.require(reader.file(before).read_bytes() == reader.file(after).read_bytes(), 'host source changed')
    declared = reader.sums(after, root / 'src')
    rows = reader.snapshot(root / 'src', ('target', '.git'))
    files = {str(root / 'src' / row['path']): row['sha256'] for row in rows if row['kind'] == 'file'}
    c.require(declared == files and rows == archive, 'host complete archive/source membership')
    c.require(reader.sums(root / 'archive-before.sha256') == {str(source_archive): PINS['archive']},
              'original host archive-before binding')
    host = root / 'product/xtask'
    product = reader.sums(root / 'product/SHA256SUMS')
    c.require(product == {str(host): PINS['host'], str(after): reader.t.ref(after)['sha256'],
                         str(root / 'archive-before.sha256'): reader.t.ref(root / 'archive-before.sha256')['sha256']},
              'original three-member host product manifest')
    reader.file(root / 'product/SHA256SUMS', PINS['product'])
    return rows


def host_attestation(ref, root, rows, source_archive, reader):
    c = reader.c
    path = reader.t.artifact(ref); reader.file(path, PINS['attestation'])
    value = reader.json(path)
    c.obj(value, ('schema', 'created_at', 'scope', 'historical_freeze_reconstructed', 'qualification',
                  'base_revision', 'dirty_source_provenance', 'original_build_statuses', 'source_tree_sha256',
                  'rust_source_listing', 'rust_source_files', 'source_members', 'source_members_sha256',
                  'source_directories', 'archive', 'host', 'product_manifest', 'source_manifests', 'inputs'),
          'current host attestation')
    c.require(value['schema'] == 'current-policy-input-attestation-v2' and
              value['historical_freeze_reconstructed'] is False and value['qualification'] is False and
              value['base_revision'] is None, 'current v2 host attestation scope')
    records = value['inputs']
    c.require(type(records) is list and records, 'attested original inputs')
    seen = {}
    for row in records:
        c.obj(row, ('path', 'sha256', 'bytes', 'mode'), 'attested input')
        c.require(row['path'] not in seen and type(row['bytes']) is int and type(row['mode']) is int,
                  'duplicate/invalid attested input')
        actual = reader.record(reader.file(Path(row['path'])))
        c.require({k: actual[k] for k in row} == row, 'attested input metadata/hash differs')
        seen[row['path']] = row['sha256']
    def bound(ref):
        path = reader.t.artifact(ref)
        c.require(seen.get(str(path)) == ref['sha256'], 'unbound host attestation reference')
    c.require(value['archive'] == reader.t.ref(source_archive) and value['host'] ==
              reader.t.ref(root / 'product/xtask') and value['product_manifest'] ==
              reader.t.ref(root / 'product/SHA256SUMS'), 'host attestation product/source binding')
    for key in ('archive', 'host', 'product_manifest'): bound(value[key])
    c.require(set(value['original_build_statuses']) == set(HOST_GATES), 'attestation eleven original gates')
    for name, row in value['original_build_statuses'].items():
        c.obj(row, ('path', 'sha256', 'exit_code'), 'attested original status')
        c.require(row['path'] == str(root / (name + '.exit')) and type(row['exit_code']) is int and
                  row['exit_code'] == 0, 'attested original status binding')
        bound({k: row[k] for k in ('path', 'sha256')}); reader.zero(Path(row['path']))
    c.require(set(value['source_manifests']) == {'archive-before.sha256', 'source-before.sha256',
                                               'source-after.sha256'}, 'host attestation manifest fields')
    for name, ref in value['source_manifests'].items():
        c.require(ref['path'] == str(root / name), 'attested source manifest path'); bound(ref)
    members = [dict(path=r['path'], sha256=r['sha256'], mode=r['mode']) for r in rows if r['kind'] == 'file']
    directories = {r['path']: r['mode'] for r in rows if r['kind'] == 'directory'}
    c.require(value['source_members'] == members and value['source_directories'] == directories and
              value['source_members_sha256'] == hashlib.sha256(json.dumps(
                  members, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), 'attested membership')
    rust = ''.join(r['sha256'] + '  ' + r['path'] + '\n' for r in members
                   if r['path'].endswith('.rs') and r['path'].startswith(PREFIXES))
    c.require(rust and value['rust_source_listing'] == rust and value['rust_source_files'] == rust.count('\n') and
              value['source_tree_sha256'] == hashlib.sha256(rust.encode()).hexdigest(), 'attested Rust source digest')
    c.require(all(seen.get(str(root / 'src' / r['path'])) == r['sha256'] for r in members),
              'source member missing from attested inputs')


def original_commands(root, inventory, reader):
    c = reader.c
    commands = reader.json(root / 'commands.json')
    c.require(type(commands) is list and len(commands) == COUNTS['commands'], 'original command count')
    phases = []
    for row in commands:
        c.obj(row, ('phase', 'argv', 'original_exit'), 'original command')
        phase = row['phase']
        c.require(type(phase) is str and re.fullmatch('[A-Za-z0-9_.-]+', phase) and
                  phase not in phases and type(row['original_exit']) is int and row['original_exit'] == 0,
                  'original command status/phase')
        phases.append(phase)
        for suffix in ('.argv.json', '.exit', '.log'):
            c.require(str(root / (phase + suffix)) in inventory, 'uninventoried original command')
        reader.zero(root / (phase + '.exit'))
        c.require(reader.json(root / (phase + '.argv.json')) == row['argv'], 'original argv differs')
    c.require(all(name in phases for name in ('rustc-version', 'build', 'transform')), 'missing build phases')
    c.require(phases.index('rustc-version') < phases.index('build') < phases.index('transform') and
              all(p.startswith('inputs-before-') for p in phases[:phases.index('rustc-version')]) and
              all(p.startswith('inputs-after-') for p in phases[phases.index('transform') + 1:]),
              'original build phase ordering')
    c.require(commands[phases.index('build')]['argv'] ==
              ['/usr/bin/just', 'with-lld', TC + '/bin/cargo', 'build', '--manifest-path',
               DEVICE + 'Cargo.toml', '--target', 'nvptx64-nvidia-cuda', '-Zbuild-std=core',
               '--release', '--target-dir', str(root / 'target')], 'unsupported PTX build argv')
    return commands


def admitted_before(rows, external, root, reader):
    c = reader.c
    records = list(external)
    for row in rows:
        if row['kind'] == 'file':
            path = str(root / 'src' / row['path'])
            records.append(dict(path=path, resolved=path, symlink=None, mode=row['mode'],
                                bytes=row['bytes'], sha256=row['sha256']))
    admitted = {}
    for row in records:
        c.obj(row, ('path', 'resolved', 'symlink', 'mode', 'bytes', 'sha256'), 'before input record')
        c.require(type(row['mode']) is int and type(row['bytes']) is int and
                  reader.record(Path(row['path'])) == row, 'before input actual bytes/metadata')
        resolved = dict(row, path=row['resolved'], symlink=None)
        for value in (row, resolved):
            c.require(value['path'] not in admitted or admitted[value['path']] == value,
                      'conflicting before admission')
            admitted[value['path']] = value
    return admitted


def depfile(row, root, admitted, reader):
    c = reader.c
    c.obj(row, ('path', 'sha256', 'text', 'relative_base', 'resolved_inputs'), 'compiler depfile')
    path = reader.file(Path(row['path']), row['sha256'])
    target = root / 'target'
    c.require(path.is_relative_to(target) and path.suffix == '.d', 'compiler depfile outside target')
    parts = path.relative_to(target).parts
    package = (len(parts) == 7 and parts[:4] == ('nvptx64-nvidia-cuda', 'release', 'build',
                                               'mesh-specialize-nvptx') and
               parts[5:] == ('out', 'mesh_specialize_nvptx.d'))
    base = root / 'src' / DEVICE if package else root / 'src'
    c.require(row['relative_base'] == str(base), 'depfile working directory')
    text = path.read_bytes().decode('ascii')
    c.require(text == row['text'] and text.endswith('\n') and '\r' not in text and '\\' not in text,
              'unsupported/changed depfile text')
    dependencies, phony, consumed = set(), set(), set()
    for line in text.splitlines():
        if not line: continue
        c.require(line.count(':') == 1, 'malformed depfile')
        left, right = line.split(':')
        c.require(re.fullmatch(r'[A-Za-z0-9_./+-]+(?: [A-Za-z0-9_./+-]+)*', left) and
                  (not right or re.fullmatch(r' [A-Za-z0-9_./+-]+(?: [A-Za-z0-9_./+-]+)*', right)),
                  'unsupported depfile path encoding')
        if not right:
            phony.update(left.split(' ')); continue
        for name in left.split(' '):
            output = Path(name)
            c.require((output if output.is_absolute() else base / output).resolve().is_relative_to(target),
                      'depfile output escapes target')
        for name in right[1:].split(' '):
            dependencies.add(name); path = Path(name)
            c.require(package or path.is_absolute(), 'unknown relative dependency base')
            relative = not path.is_absolute()
            path = Path(os.path.normpath(path if not relative else base / path))
            resolved = path.resolve(strict=True)
            c.require(not relative or resolved.is_relative_to(base), 'dependency escapes package')
            c.require(str(path) in admitted and reader.record(path) == admitted[str(path)] and
                      str(resolved) in admitted, 'consumed dependency not admitted BEFORE compiler')
            consumed.add(str(resolved))
    c.require(dependencies and phony <= dependencies and row['resolved_inputs'] == sorted(consumed),
              'depfile consumed membership mismatch')
    return consumed


def closure_binding(root, manifest, inventory, rows, reader):
    c = reader.c
    path = reader.file(root / 'compiler-input-closure.json', PINS['closure'])
    closure = reader.json(path)
    c.obj(closure, ('schema', 'closed', 'historical_claim', 'qualified', 'toolchain',
                   'source_archive_sha256', 'expected_raw_sha256', 'expected_ptx_sha256',
                   'raw_ptx_sha256', 'transformed_ptx_sha256', 'source_inventory_sha256',
                   'external_inventory_sha256', 'environment_sha256', 'depfiles', 'consumed_inputs', 'scope'),
          'resolved compiler input closure')
    c.require(closure['schema'] == 'coherent-coefficient-resolved-inputs-v1' and
              closure['closed'] is True and closure['historical_claim'] is False and
              closure['qualified'] is False and closure['toolchain'] == TC, 'closure scope/toolchain')
    c.require(closure['source_archive_sha256'] == PINS['archive'] and
              closure['expected_raw_sha256'] == closure['raw_ptx_sha256'] == PINS['raw'] and
              closure['expected_ptx_sha256'] == closure['transformed_ptx_sha256'] == PINS['ptx'] and
              manifest['resolved_input_closure_sha256'] == PINS['closure'], 'closure product identities')
    for name, field in (('source-members.before.json', 'source_inventory_sha256'),
                        ('external-inputs.before.json', 'external_inventory_sha256'),
                        ('environment.allowlist.json', 'environment_sha256')):
        c.require(inventory.get(str(root / name)) == closure[field], 'closure before inventory binding')
    external = reader.json(root / 'external-inputs.before.json')
    c.require(external == reader.json(root / 'external-inputs.after.json') and
              reader.file(root / 'external-inputs.before.json').read_bytes() ==
              reader.file(root / 'external-inputs.after.json').read_bytes(), 'external before/after changed')
    c.require(type(external) is list and len({r['path'] for r in external}) == len(external),
              'external duplicate/malformed inventory')
    admitted = admitted_before(rows, external, root, reader)
    library = Path(TC) / 'lib/rustlib/src/rust/library'
    installed = reader.snapshot(library)
    c.require(all(str(library / r['path']) in admitted for r in installed if r['kind'] == 'file'),
              'rust-src regular file absent from before inventory')
    c.require(any(r['sha256'] == PINS['builder'] for r in external), 'unbound original PTX builder')
    c.require(manifest['source_archive']['path'] in admitted and
              admitted[manifest['source_archive']['path']]['sha256'] == PINS['archive'],
              'source archive not admitted before compilation')
    for name in ('rustc', 'cargo'):
        c.require(TC + '/bin/' + name in admitted, 'compiler binary not admitted before build')
    depfiles = closure['depfiles']
    c.require(type(depfiles) is list and len(depfiles) == COUNTS['depfiles'] and
              len({r['path'] for r in depfiles}) == len(depfiles), 'compiler depfile membership')
    actual = {str(p) for p in (root / 'target').rglob('*.d')}
    c.require(actual == {r['path'] for r in depfiles}, 'missing or additional actual compiler depfile')
    reader.depfiles[root / 'target'] = actual
    consumed = set()
    for row in depfiles: consumed.update(depfile(row, root, admitted, reader))
    c.require(len(consumed) == COUNTS['consumed'] and closure['consumed_inputs'] ==
              [admitted[name] for name in sorted(consumed)], 'resolved before-input closure differs')
    # Never add post-build discoveries to the original admitted inventory.
    return closure


def ptx_binding(root, archive, archive_ref, reader):
    c = reader.c
    reader.no_signal(root)
    inventory = reader.sums(root / 'SHA256SUMS', root)
    reader.file(root / 'SHA256SUMS', PINS['inventory'])
    actual = {str(root / row['path']) for row in reader.snapshot(root, EXCLUDED)
              if row['kind'] == 'file' and row['path'] != 'SHA256SUMS'}
    c.require(actual == set(inventory), 'PTX original receipt membership differs')
    for name in ('wrapper-original', 'postcheck', 'wrapper'): reader.zero(root / (name + '.exit'))
    manifest = reader.json(root / 'manifest.json')
    c.require(manifest['schema'] == 'attention-coefficient-ptx-build-v2' and
              manifest['qualified'] is False and manifest['historical_exit_claim'] is False and
              manifest['candidate_only'] is True and manifest['failure'] is None and
              manifest['resolved_input_closure_complete'] is True and
              all(type(manifest[k]) is int and manifest[k] == 0 for k in
                  ('original_exit', 'postcheck_exit', 'final_exit')), 'original PTX build failure/scope')
    c.require(manifest['source_archive'] == archive_ref and manifest['expected_raw_sha256'] ==
              manifest['raw_ptx_sha256'] == PINS['raw'] and manifest['expected_ptx_sha256'] ==
              manifest['transformed_ptx_sha256'] == PINS['ptx'], 'PTX manifest source/raw/final')
    c.unique_strings(manifest['limitations'], 'original PTX limitations')
    for name, pin in (('raw-compiler.ptx', 'raw'), ('probes.ptx', 'ptx')): reader.file(root / name, PINS[pin])
    reader.file(root / 'target/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx', PINS['raw'])
    before, after = root / 'source-members.before.json', root / 'source-members.after.json'
    c.require(reader.file(before).read_bytes() == reader.file(after).read_bytes(), 'PTX source changed')
    rows = reader.json(before)
    c.require(rows == archive == reader.snapshot(root / 'src'), 'PTX full archive/source membership')
    env = reader.json(root / 'environment.allowlist.json')
    c.require(all(env.get(k) == v for k, v in dict(RUSTUP_TOOLCHAIN='nightly-2026-09-25',
                  RUSTC=TC + '/bin/rustc', RUSTC_WRAPPER='', RUSTFLAGS='-Ctarget-cpu=sm_120a',
                  CARGO_NET_OFFLINE='true', SCCACHE_DISABLE='1', CARGO_TARGET_DIR=str(root / 'target'),
                  HOME=str(root / 'home')).items()), 'actual PTX compiler environment')
    commands = original_commands(root, inventory, reader)
    closure = closure_binding(root, manifest, inventory, rows, reader)
    return dict(inventory=reader.t.ref(root / 'SHA256SUMS'),
                closure=reader.t.ref(root / 'compiler-input-closure.json'), commands=len(commands),
                consumed_inputs=len(closure['consumed_inputs']), limitations=manifest['limitations'])


def bind(request, current, tracked, checker, absolute):
    r = Reader(tracked, checker, absolute); c = checker
    identity = tracked.load(tracked.artifact(request['product_identity']))
    c.obj(identity, ('schema', 'host_build_root', 'ptx_build_root', 'host_attestation'), 'separate product identity')
    c.require(identity['schema'] == SCHEMA, 'separate product schema')
    host_root, ptx_root = (absolute(identity[k]) for k in ('host_build_root', 'ptx_build_root'))
    c.require(host_root != ptx_root and not host_root.is_relative_to(ptx_root) and
              not ptx_root.is_relative_to(host_root), 'overlapping original builds')
    archive = tracked.artifact(request['product_source_archive']); r.file(archive, PINS['archive'])
    receipt = tracked.artifact(request['product_build_receipt'])
    c.require(receipt == host_root / 'product/SHA256SUMS', 'original host product receipt path')
    c.require(current['inputs']['xtask'] == dict(path=str(host_root / 'product/xtask'), sha256=PINS['host']) and
              current['inputs']['ptx'] == dict(path=str(ptx_root / 'probes.ptx'), sha256=PINS['ptx']),
              'current separate product binding')
    rows = archive_rows(archive, r)
    source = host_binding(host_root, rows, archive, r)
    host_attestation(identity['host_attestation'], host_root, source, archive, r)
    ptx = ptx_binding(ptx_root, rows, request['product_source_archive'], r)
    r.finish(); tracked.product_rechecks.append(r.finish)
    return dict(identity=request['product_identity'], source_archive=request['product_source_archive'],
                build_receipt=request['product_build_receipt'], host_attestation=identity['host_attestation'],
                statuses={name: tracked.ref(host_root / (name + '.exit')) for name in HOST_GATES},
                ptx_build=ptx, historical_claim=False, qualified=False, external_gaps=ptx['limitations'])
