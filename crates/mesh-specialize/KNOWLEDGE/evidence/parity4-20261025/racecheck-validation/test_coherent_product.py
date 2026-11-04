"""Synthetic separate-build receipts. No compiler, shell, GPU or replay execution."""
import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import test_fresh_admission as old

a = old.a
p = a.coherent


class SeparateProductTest(unittest.TestCase):
    def put(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if type(value) is bytes else json.dumps(value).encode())
        return path

    def ref(self, path):
        return dict(path=str(path), sha256=a.reuse.file_hash(path))

    def snapshot(self, root):
        return p.Reader(a.Inputs(), a.c, a.absolute).snapshot(root)

    def sums(self, path, members, base=None):
        self.put(path, ''.join(self.ref(f)['sha256'] + '  ' +
                 (f.relative_to(base).as_posix() if base else str(f)) + '\n'
                 for f in sorted(members)).encode())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.host, self.ptx = self.base / 'host', self.base / 'device'
        self.tc = self.base / 'toolchain'
        self.addCleanup(patch.stopall)
        patch.object(p, 'TC', str(self.tc)).start()
        patch.object(p, 'COUNTS', dict(source=2, commands=159, depfiles=5, consumed=3)).start()
        self.pins = dict(p.PINS); patch.object(p, 'PINS', self.pins).start()
        self.source = self.host / 'src'
        self.project = self.put(self.source / p.DEVICE / 'probes.rs', b'fixture Rust input\n')
        self.put(self.source / 'crates/mesh-specialize/src/host.rs', b'fixture host input\n')
        self.archive = self.base / 'source.tar'
        with tarfile.open(self.archive, 'w') as archive: archive.add(self.source, arcname='.')
        source_rows = self.snapshot(self.source)
        for row in source_rows:
            dest = self.ptx / 'src' / row['path']
            if row['kind'] == 'directory': dest.mkdir(parents=True, exist_ok=True)
            else: self.put(dest, (self.source / row['path']).read_bytes()).chmod(row['mode'])
        for row in source_rows:
            if row['kind'] == 'directory': (self.ptx / 'src' / row['path']).chmod(row['mode'])
        self.x = self.put(self.host / 'product/xtask', b'inert host executable\n')
        self.raw = self.put(self.ptx / 'raw-compiler.ptx', b'fixture raw PTX\n')
        self.final = self.put(self.ptx / 'probes.ptx', b'fixture transformed PTX\n')
        self.put(self.ptx / 'target/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx', self.raw.read_bytes())
        for phase in p.HOST_GATES: self.put(self.host / (phase + '.exit'), b'0\n')
        listing = ''.join(self.ref(f)['sha256'] + '  ./' + f.relative_to(self.source).as_posix() + '\n'
                          for f in sorted(self.source.rglob('*')) if f.is_file()).encode()
        for phase in ('before', 'after'): self.put(self.host / ('source-' + phase + '.sha256'), listing)
        self.sums(self.host / 'archive-before.sha256', [self.archive])
        self.sums(self.host / 'product/SHA256SUMS', [self.x, self.host / 'source-after.sha256',
                                                   self.host / 'archive-before.sha256'])
        self.attestation = self.make_attestation(source_rows)
        self.attestation_path = self.put(self.base / 'attestation.json', self.attestation)
        library = self.tc / 'lib/rustlib/src/rust/library'
        self.simd = self.put(library / 'portable-simd/crates/core_simd/src/mod.rs', b'simd fixture\n')
        self.arch = self.put(library / 'stdarch/crates/core_arch/src/nvptx/mod.rs', b'arch fixture\n')
        self.builder = self.put(self.base / 'build-attention-coefficient-ptx.sh', b'inert original builder\n')
        rustc = self.put(self.tc / 'bin/rustc', b'inert rustc\n')
        cargo = self.put(self.tc / 'bin/cargo', b'inert cargo\n')
        reader = p.Reader(a.Inputs(), a.c, a.absolute)
        self.external = [reader.record(f) for f in (self.archive, self.simd, self.arch, self.builder, rustc, cargo)]
        for phase in ('before', 'after'):
            self.put(self.ptx / ('external-inputs.' + phase + '.json'), self.external)
            self.put(self.ptx / ('source-members.' + phase + '.json'), self.snapshot(self.ptx / 'src'))
        env = dict(RUSTUP_TOOLCHAIN='nightly-2026-09-25', RUSTC=str(rustc), RUSTC_WRAPPER='',
                   RUSTFLAGS='-Ctarget-cpu=sm_120a', CARGO_NET_OFFLINE='true', SCCACHE_DISABLE='1',
                   CARGO_TARGET_DIR=str(self.ptx / 'target'), HOME=str(self.ptx / 'home'))
        self.put(self.ptx / 'environment.allowlist.json', env)
        names = ['nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.d',
                 'nvptx64-nvidia-cuda/release/build/mesh-specialize-nvptx/id/out/mesh_specialize_nvptx.d',
                 'nvptx64-nvidia-cuda/release/build/core/id/out/core.d',
                 'nvptx64-nvidia-cuda/release/build/compiler_builtins/id/out/compiler_builtins.d',
                 'release/build/compiler_builtins/id/out/build_script_build.d']
        depfiles = []; project = self.ptx / 'src' / p.DEVICE / 'probes.rs'
        for name in names:
            path = self.ptx / 'target' / name; package = '/mesh-specialize-nvptx/' in name
            text = f'{path}: ' + ('probes.rs' if package else str(project)) + f' {self.simd} {self.arch}\n'
            self.put(path, text.encode())
            depfiles.append(dict(**self.ref(path), text=text,
                relative_base=str(self.ptx / 'src' / p.DEVICE if package else self.ptx / 'src'),
                resolved_inputs=sorted(map(str, (project, self.simd, self.arch)))))
        admitted = p.admitted_before(self.snapshot(self.ptx / 'src'), self.external, self.ptx, reader)
        self.closure = dict(schema='coherent-coefficient-resolved-inputs-v1', closed=True,
            historical_claim=False, qualified=False, toolchain=str(self.tc), source_archive_sha256=self.ref(self.archive)['sha256'],
            expected_raw_sha256=self.ref(self.raw)['sha256'], expected_ptx_sha256=self.ref(self.final)['sha256'],
            raw_ptx_sha256=self.ref(self.raw)['sha256'], transformed_ptx_sha256=self.ref(self.final)['sha256'],
            source_inventory_sha256=self.ref(self.ptx / 'source-members.before.json')['sha256'],
            external_inventory_sha256=self.ref(self.ptx / 'external-inputs.before.json')['sha256'],
            environment_sha256=self.ref(self.ptx / 'environment.allowlist.json')['sha256'], depfiles=depfiles,
            consumed_inputs=[admitted[n] for n in sorted(map(str, (project, self.simd, self.arch)))],
            scope='synthetic resolved input receipt')
        phases = [f'inputs-before-{i}' for i in range(75)] + ['rustc-version', 'build', 'transform'] + [
                  f'inputs-after-{i}' for i in range(81)]
        commands = []
        for phase in phases:
            argv = ['/inert/tool', phase]
            if phase == 'build':
                argv = ['/usr/bin/just', 'with-lld', str(cargo), 'build', '--manifest-path', p.DEVICE + 'Cargo.toml',
                        '--target', 'nvptx64-nvidia-cuda', '-Zbuild-std=core', '--release', '--target-dir', str(self.ptx / 'target')]
            commands.append(dict(phase=phase, argv=argv, original_exit=0))
            self.put(self.ptx / (phase + '.argv.json'), argv)
            self.put(self.ptx / (phase + '.exit'), b'0\n')
            self.put(self.ptx / (phase + '.log'), b'inert original output\n')
        self.put(self.ptx / 'commands.json', commands)
        for phase in ('wrapper-original', 'postcheck', 'wrapper'): self.put(self.ptx / (phase + '.exit'), b'0\n')
        self.manifest = dict(schema='attention-coefficient-ptx-build-v2', qualified=False, historical_exit_claim=False,
            candidate_only=True, failure=None, resolved_input_closure_complete=True, source_archive=self.ref(self.archive),
            expected_raw_sha256=self.ref(self.raw)['sha256'], raw_ptx_sha256=self.ref(self.raw)['sha256'],
            expected_ptx_sha256=self.ref(self.final)['sha256'], transformed_ptx_sha256=self.ref(self.final)['sha256'],
            original_exit=0, postcheck_exit=0, final_exit=0, limitations=['synthetic fixture, not native proof'])
        self.identity_path = self.put(self.base / 'identity.json', dict(schema=p.SCHEMA,
            host_build_root=str(self.host), ptx_build_root=str(self.ptx), host_attestation=self.ref(self.attestation_path)))
        self.current = dict(inputs=dict(xtask=self.ref(self.x), ptx=self.ref(self.final)))
        self.request = dict(product_identity=self.ref(self.identity_path), product_source_archive=self.ref(self.archive),
                            product_build_receipt=self.ref(self.host / 'product/SHA256SUMS'))
        self.reseal()

    def make_attestation(self, rows):
        members = [dict(path=r['path'], sha256=r['sha256'], mode=r['mode']) for r in rows if r['kind'] == 'file']
        rust = ''.join(r['sha256'] + '  ' + r['path'] + '\n' for r in members
                       if r['path'].endswith('.rs') and r['path'].startswith(p.PREFIXES))
        files = [f for f in self.source.rglob('*') if f.is_file()] + [
            self.archive, self.x, self.host / 'product/SHA256SUMS', self.host / 'archive-before.sha256',
            self.host / 'source-before.sha256', self.host / 'source-after.sha256'] + [
            self.host / (n + '.exit') for n in p.HOST_GATES]
        inputs = [dict(**self.ref(f), bytes=f.stat().st_size, mode=f.stat().st_mode & 0o777) for f in files]
        return dict(schema='current-policy-input-attestation-v2', created_at='fixture', scope='CURRENT-readnot-historicalfreeze',
            historical_freeze_reconstructed=False, qualification=False, base_revision=None, dirty_source_provenance='fixture',
            archive=self.ref(self.archive), host=self.ref(self.x), product_manifest=self.ref(self.host / 'product/SHA256SUMS'),
            inputs=inputs, source_members=members, source_directories={r['path']:r['mode'] for r in rows if r['kind']=='directory'},
            source_members_sha256=p.hashlib.sha256(json.dumps(members, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            rust_source_listing=rust, rust_source_files=rust.count('\n'), source_tree_sha256=p.hashlib.sha256(rust.encode()).hexdigest(),
            original_build_statuses={n:dict(**self.ref(self.host / (n + '.exit')), exit_code=0) for n in p.HOST_GATES},
            source_manifests={n:self.ref(self.host / n) for n in ('archive-before.sha256','source-before.sha256','source-after.sha256')})

    def reseal(self):
        self.put(self.ptx / 'compiler-input-closure.json', self.closure)
        self.manifest['resolved_input_closure_sha256'] = self.ref(self.ptx / 'compiler-input-closure.json')['sha256']
        self.put(self.ptx / 'manifest.json', self.manifest)
        self.sums(self.ptx / 'SHA256SUMS', [f for f in self.ptx.iterdir() if f.is_file() and f.name != 'SHA256SUMS'], self.ptx)
        self.pins.update(archive=self.ref(self.archive)['sha256'], host=self.ref(self.x)['sha256'],
            raw=self.ref(self.raw)['sha256'], ptx=self.ref(self.final)['sha256'],
            product=self.ref(self.host / 'product/SHA256SUMS')['sha256'], builder=self.ref(self.builder)['sha256'],
            attestation=self.ref(self.attestation_path)['sha256'], closure=self.ref(self.ptx / 'compiler-input-closure.json')['sha256'],
            inventory=self.ref(self.ptx / 'SHA256SUMS')['sha256'])

    def bind(self, tracked=None):
        return a.product_binding(self.request, self.current, tracked or a.Inputs())

    def test_positive_real_byte_checks_and_recheck(self):
        tracked = a.Inputs(); result = self.bind(tracked)
        self.assertFalse(result['historical_claim'] or result['qualified'])
        self.assertEqual(set(result['statuses']), set(p.HOST_GATES))
        self.assertEqual(result['ptx_build']['commands'], 159)
        self.assertEqual(result['ptx_build']['consumed_inputs'], 3)
        self.assertIn(str(self.simd), tracked.refs); tracked.recheck()
        self.arch.write_bytes(b'changed after admission\n')
        with self.assertRaises(ValueError): tracked.recheck()

    def test_every_host_and_ptx_original_status_rejects(self):
        files = [self.host / (name + '.exit') for name in p.HOST_GATES] + list(self.ptx.glob('*.exit'))
        for path in files:
            saved = path.read_bytes(); path.write_bytes(b'7\n')
            with self.subTest(path=path), self.assertRaises(ValueError): self.bind()
            path.write_bytes(saved)

    def test_archive_source_product_raw_and_dependency_corruption(self):
        paths = [self.archive, self.project, self.host / 'source-before.sha256', self.host / 'source-after.sha256',
                 self.host / 'archive-before.sha256', self.host / 'product/SHA256SUMS', self.x, self.raw, self.final,
                 self.simd, self.arch, self.builder, self.attestation_path, self.ptx / 'manifest.json', self.ptx / 'commands.json',
                 self.ptx / 'external-inputs.before.json', self.ptx / 'external-inputs.after.json',
                 self.ptx / 'source-members.before.json', self.ptx / 'source-members.after.json',
                 self.ptx / 'environment.allowlist.json', self.ptx / 'compiler-input-closure.json',
                 self.ptx / 'target/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx']
        paths += sorted((self.ptx / 'target').rglob('*.d'))
        for path in paths:
            saved = path.read_bytes(); path.write_bytes(saved + b'changed\n')
            with self.subTest(path=path), self.assertRaises((ValueError, OSError)): self.bind()
            path.write_bytes(saved)

    def test_missing_source_member_and_new_member(self):
        saved = self.project.read_bytes(); self.project.unlink()
        with self.assertRaises((ValueError, OSError)): self.bind()
        self.project.write_bytes(saved)
        extra = self.put(self.ptx / 'src/late.rs', b'late source\n')
        with self.assertRaises(ValueError): self.bind()
        extra.unlink()
        self.put(self.tc / 'lib/rustlib/src/rust/library/portable-simd/late.rs', b'late external\n')
        with self.assertRaises(ValueError): self.bind()

    def test_resealed_claim_cannot_admit_dependency_missing_before_build(self):
        external = [row for row in self.external if row['path'] != str(self.simd)]
        for phase in ('before', 'after'): self.put(self.ptx / ('external-inputs.' + phase + '.json'), external)
        self.closure['external_inventory_sha256'] = self.ref(self.ptx / 'external-inputs.before.json')['sha256']
        self.reseal()
        with self.assertRaises(ValueError): self.bind()

    def test_resealed_false_closure_missing_depfile_and_forged_consumed_rows(self):
        original = copy.deepcopy(self.closure)
        for mutation in ('closed', 'source', 'raw', 'inputs', 'depfiles', 'base', 'text'):
            self.closure = copy.deepcopy(original)
            if mutation == 'closed': self.closure['closed'] = False
            elif mutation == 'source': self.closure['source_archive_sha256'] = '0' * 64
            elif mutation == 'raw': self.closure['raw_ptx_sha256'] = '0' * 64
            elif mutation == 'inputs': self.closure['consumed_inputs'].pop()
            elif mutation == 'depfiles': self.closure['depfiles'].pop()
            elif mutation == 'base': self.closure['depfiles'][0]['relative_base'] = str(self.base)
            else: self.closure['depfiles'][0]['text'] += 'forged:\n'
            self.reseal()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): self.bind()

    def test_v1_and_missing_xtask_gate_not_eligible_even_resealed(self):
        original = copy.deepcopy(self.attestation)
        for mutation in ('v1', *p.HOST_GATES, 'members', 'source_hash', 'base_revision'):
            value = copy.deepcopy(original)
            if mutation == 'v1': value['schema'] = 'current-policy-input-attestation-v1'
            elif mutation in p.HOST_GATES: del value['original_build_statuses'][mutation]
            elif mutation == 'members': value['source_members'].pop()
            elif mutation == 'source_hash': value['source_tree_sha256'] = '0' * 64
            else: value['base_revision'] = 'a' * 40
            self.put(self.attestation_path, value)
            identity = json.loads(self.identity_path.read_bytes()); identity['host_attestation'] = self.ref(self.attestation_path)
            self.put(self.identity_path, identity); self.request['product_identity'] = self.ref(self.identity_path)
            self.reseal()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): self.bind()

    def test_resealed_original_command_status_and_missing_receipt_reject(self):
        path = self.ptx / 'commands.json'; original = json.loads(path.read_bytes())
        value = copy.deepcopy(original); value[76]['original_exit'] = 7
        self.put(path, value); self.reseal()
        with self.assertRaises(ValueError): self.bind()
        self.put(path, original)
        status = self.ptx / 'build.exit'; status.unlink(); self.reseal()
        with self.assertRaises((ValueError, OSError)): self.bind()

    def test_malformed_escaping_and_unadmitted_depfile_paths(self):
        original = copy.deepcopy(self.closure)
        path = Path(original['depfiles'][1]['path']); saved = path.read_bytes()
        for dependency in ('bad\\ name', '../host.rs', 'missing.rs', '$(INPUT)', 'probes.rs:other'):
            self.closure = copy.deepcopy(original)
            text = f'{path}: {dependency}\n'; self.put(path, text.encode())
            self.closure['depfiles'][1].update(text=text, sha256=self.ref(path)['sha256'])
            self.reseal()
            with self.subTest(dependency=dependency), self.assertRaises((ValueError, OSError)): self.bind()
            path.write_bytes(saved)

    def test_metadata_signal_and_membership_rechecks(self):
        for mutation in ('mode', 'signal', 'depfile', 'source'):
            tracked = a.Inputs(); self.bind(tracked)
            victim = None; mode = self.arch.stat().st_mode & 0o777
            if mutation == 'mode': self.arch.chmod(mode ^ 0o100)
            elif mutation == 'signal': victim = self.put(self.host / 'wrapper.signal', b'15\n')
            elif mutation == 'depfile': victim = self.put(self.ptx / 'target/late.d', b'x: y\n')
            else: victim = self.put(self.host / 'src/late.rs', b'late\n')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): tracked.recheck()
            if victim is not None: victim.unlink()
            self.arch.chmod(mode)

    def test_unknown_schema_and_current_path_binding_reject(self):
        original = json.loads(self.identity_path.read_bytes())
        value = dict(original, schema='unknown-product-v9')
        self.put(self.identity_path, value); self.request['product_identity'] = self.ref(self.identity_path)
        with self.assertRaises(ValueError): self.bind()
        self.put(self.identity_path, original); self.request['product_identity'] = self.ref(self.identity_path)
        for field in ('xtask', 'ptx'):
            saved = self.current['inputs'][field]
            self.current['inputs'][field] = self.ref(self.archive)
            with self.subTest(field=field), self.assertRaises(ValueError): self.bind()
            self.current['inputs'][field] = saved
        self.request['product_source_archive']['sha256'] = '0' * 64
        with self.assertRaises(ValueError): self.bind()

    def full_request_fixture(self):
        # Reuse the full retained-family/fake-replay fixture. Product admission,
        # collection inventory and coverage validation all remain real.
        f = old.AdmissionTest('test_synthetic_success_replays_both_and_cli_preserves_origin')
        f.setUp(); self.addCleanup(f.doCleanups)
        replacements = {str(f.fixture.roles['xtask']): str(self.x),
                        str(f.fixture.roles['ptx']): str(self.final)}
        for path in f.root.glob('*.command'):
            text = path.read_text()
            for source, target in replacements.items(): text = text.replace(source, target)
            path.write_text(text)
        f.fixture.roles.update(xtask=self.x, ptx=self.final)
        f.current['inputs'].update(self.current['inputs'])
        for name in ('product_identity', 'product_source_archive', 'product_build_receipt'):
            f.request[name] = copy.deepcopy(self.request[name])
            f.review['bindings'][name] = copy.deepcopy(self.request[name])
        for name in ('config', 'manifest', 'families'):
            path = Path(f.request[name]['path']); value = json.loads(path.read_bytes())
            config = value if name == 'config' else value['config']
            config['inputs'] = copy.deepcopy(f.current['inputs'])
            if name == 'families':
                for family in value['families']:
                    for key in ('race_command', 'coverage_command'):
                        family[key] = f.ref(Path(family[key]['path']))
            path.write_text(json.dumps(value))
        f.review['derivers']['coherent_product'] = f.ref(Path(p.__file__).resolve())
        f.refresh_collection(); f.reseal_sidecars()
        return f

    def test_full_admission_requires_reviewed_coherent_deriver(self):
        f = self.full_request_fixture()
        correct = copy.deepcopy(f.review['derivers']['coherent_product'])
        for value in (None, f.ref(Path(a.__file__).resolve()), dict(correct, sha256='0' * 64)):
            if value is None: f.review['derivers'].pop('coherent_product', None)
            else: f.review['derivers']['coherent_product'] = value
            f.refresh()
            with self.subTest(value=value), self.assertRaises(ValueError): a.validate(f.path)
            self.assertFalse((f.base / 'replay-calls').exists())
        f.review['derivers']['coherent_product'] = correct; f.refresh()
        result = a.validate(f.path)
        self.assertEqual(result['validation_exit_code'], 0)
        self.assertEqual(result['product_binding']['ptx_build']['commands'], 159)
        self.assertEqual(len((f.base / 'replay-calls').read_text().splitlines()), 2)
        self.assertFalse(result['product_binding']['qualified'])

    def test_runner_preflight_requires_same_reviewed_coherent_deriver(self):
        # Execute the exact embedded preflight try-body with the same admission
        # module instance used by the synthetic product fixture. Only import/
        # argv plumbing is supplied; no validator or success predicate is mocked.
        import ast
        import contextlib
        import io
        import sys
        f = self.full_request_fixture()
        here = Path(a.__file__).resolve().parent.parent
        script = here / 'fresh_racecheck.sh'
        code = script.read_text().split("<<'PYFRESH'\n", 1)[1].split('\nPYFRESH\n', 1)[0]
        body = next(node for node in ast.parse(code).body if isinstance(node, ast.Try))
        program = compile(ast.Module(body=[body], type_ignores=[]), str(script), 'exec')
        selectors = self.put(f.base / 'selectors.json', {})
        policy = self.put(f.base / 'policy.json', dict(schema='ordinary-verify-policy-expectation-v1', expectation=a.POLICY))
        correct = copy.deepcopy(f.review['derivers']['coherent_product'])
        for value in (None, f.ref(Path(a.__file__).resolve()), dict(correct, sha256='0' * 64), correct):
            if value is None: f.review['derivers'].pop('coherent_product', None)
            else: f.review['derivers']['coherent_product'] = value
            f.refresh()
            namespace = dict(a=a, Path=Path, sys=sys, here=str(here), request=str(f.path),
                expected=f.ref(f.path)['sha256'], kv='bf16', graph='off', live_gpu='',
                selectors=str(selectors), policy=str(policy))
            namespace.update({name: f.current['inputs'][key]['path'] for name, key in
                              dict(x='xtask', ptx='ptx', model='model', prompt='prompt').items()})
            namespace.update({name: f.current['tools'][key]['path'] for name, key in
                              dict(san='sanitizer', prof='profiler', disasm='disassembler', replay='replay').items()})
            stdout, stderr = io.StringIO(), io.StringIO()
            with self.subTest(value=value), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                if value == correct:
                    exec(program, namespace)
                    rows = dict(line.split('  ', 1)[::-1] for line in stdout.getvalue().splitlines())
                    self.assertEqual(rows[str(Path(p.__file__).resolve())], correct['sha256'])
                else:
                    with self.assertRaises(SystemExit) as rejected: exec(program, namespace)
                    self.assertEqual(rejected.exception.code, 2)
            self.assertFalse((f.base / 'replay-calls').exists())


if __name__ == '__main__': unittest.main()
