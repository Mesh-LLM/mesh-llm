"""Synthetic retained-layout fixtures only: no GPU or replay subprocess runs."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('fresh_inventory', Path(__file__).with_name('fresh_family_inventory.py'))
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


class InventoryTest(unittest.TestCase):
    def put(self, name, value):
        p = self.root / name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value) if type(value) in (dict, list) else value)
        return p

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve(); self.root = self.base / 'collection'; self.root.mkdir()
        self.external = self.base / 'external'; self.external.mkdir()
        roles = ['script', 'collector', 'xtask', 'ptx', 'model', 'prompt', 'families', 'runner', 'checker', 'reuse', 'sanitizer', 'replay', 'policy', 'supervisor']
        self.roles = {}
        for name in roles:
            p = self.external / name; p.write_text('fixture input\n'); self.roles[name] = p
        self.roles['checker'] = Path(f.c.__file__).resolve(); self.roles['reuse'] = Path(f.reuse.__file__).resolve()
        self.roles['families'].write_text('kernel\n'); self.roles['prompt'].write_text(','.join(['1'] * 2049))
        self.roles['policy'].write_text(json.dumps(dict(schema='ordinary-verify-policy-expectation-v1',
            expectation='ordinary-exact-default-v1')))
        self.manifest = self.base / 'inputs.sha256'
        self.manifest.write_text(''.join(f.reuse.file_hash(self.roles[n]) + '  ' + str(self.roles[n]) + '\n' for n in roles))
        for name in ('expected-inputs.sha256', 'inputs-before.sha256', 'inputs-after.sha256'): self.put(name, self.manifest.read_text())
        self.put('collector-status.txt', 'original_exit=0\npostcheck_failed=0\nfinal_exit=0\n')
        for item in ('services', 'containers', 'comfy'):
            for arm in ('before', 'after'): self.put(item + '-' + arm + '.txt', 'false\n')
        for name in ('input-check-before.log', 'input-check-after.log', 'effective-environment.txt', 'gpu-identity.command', 'gpu-identity.log',
                     'gpu-free.command', 'gpu-free.log', 'sanitizer-version.command', 'sanitizer-version.log', 'snapshot-before.log',
                     'snapshot-after.log', 'cleanup.txt', 'replay-build-version.txt'): self.put(name, 'synthetic receipt\n')
        for name in ('gpu-identity', 'gpu-free', 'sanitizer-version'): self.put(name + '.exit', '0\n')
        self.put('reviewed-families.txt', 'kernel\n'); self.put('family-plan.tsv', 'kernel\tkernel\t0\t-\n'); self.put('completed-families.txt', 'kernel\n')
        case = dict(prompt_tokens=2049, chunk_rows=2048, capacity=40960, output_tokens=16, path='fresh', depth=4,
                    graph='off', kv='bf16', stop_tokens=[], failure='none')
        self.put('cases.json', [case])
        self.env = dict(CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048',
            MESH_SPECIALIZE_KV_DTYPE='bf16', MESH_SPECIALIZE_DECODE_GRAPH='off', MESH_SPECIALIZE_VERIFY_GRAPH='off', MESH_SPECIALIZE_CANONICAL_TARGET='off')
        self.put('effective-environment.txt', ''.join(k+'='+v+'\n' for k,v in sorted(self.env.items())))
        envpath = self.put('kernel.environment.json', self.env)
        self.put('kernel.environment.sha256', f.reuse.file_hash(envpath) + '  ' + str(envpath) + '\n')
        g = dict(requested=True, handles_resolved=True, full_canonical_precedence=False, qkv_enqueues=1, z_enqueues=1, recorded_conv_enqueues=1,
            ordinary_verify_policy=dict(schema='ordinary-verify-policy-v1', selection='ordinary-exact', source='binary-default', effective=dict(input=True, output=True, mlp=True, attention=True)),
            output=dict(requested=True, handle_resolved=True, enqueues=1), verify_mlp=dict(requested=True, handles_resolved=True), verify_attention=dict(requested=True, handles_resolved=True))
        for k in ('nvfp4_swiglu_enqueues','nvfp4_down_add_enqueues','fp8_gate_enqueues','fp8_up_enqueues','fp8_silu_enqueues','fp8_down_add_enqueues'): g['verify_mlp'][k] = 1
        for k in ('q_with_gate_enqueues','k_enqueues','v_enqueues','output_add_enqueues','split_reduce_enqueues'): g['verify_attention'][k] = 1
        report = dict(schema='prefill-boundary-v2', claim='phase-b-evidence-only', all_passed=True, error=None,
            request=dict({k:v for k,v in case.items() if k != 'prompt_tokens'}, tokens=[1]*2049),
            execution=dict(canonical_target=dict(enabled=False), gdn_fusion_schedule=dict(canonical_input=g)))
        for arm in ('run','skip'): report[arm] = dict(failure=None, continuation=dict(ordinary_ids=[2]*16, speculative_ids=[2]*16, stopped=False, discarded_after_stop=0))
        for tool, stem, folder in (('racecheck','kernel','out-kernel'),('memcheck','kernel.coverage','cov-kernel')):
            p = self.put(folder + '/case-0000.json', report)
            self.put(stem + '.exit','0\n'); self.put(stem + '-replay.exit','0\n'); self.put(stem + '-replay.log','synthetic replay\n')
            self.put(stem + '-replay.json', dict(schema='prefill-boundary-replay-v1', input_report_sha256=f.reuse.file_hash(p), all_passed=True, error=None, claim='phase-b-evidence-only', comparator='mesh_specialize::kernels::prefill_boundary_check::compare::trials'))
            env = ['env', *[k+'='+v for k,v in self.env.items()]]
            native = [str(self.roles['xtask']),'specialize','qwen-prefill-boundary-check','--artifact',str(self.roles['model']),'--tokens','@'+str(self.roles['prompt']),'--ptx',str(self.roles['ptx']),'--device','0','--cases',str(self.root/'cases.json'),'--output',str(p.parent)]
            options = ['--error-exitcode','3'] if tool == 'racecheck' else ['--dump-kernel-launches','--print-limit','0','--show-backtrace','no','--log-file',str(self.root/'kernel.dump')]
            self.put(stem+'.command', ' '.join(env+[str(self.roles['sanitizer']),'--tool',tool,'--kernel-name','kns=kernel']+options+native)+'\n')
            self.put(stem+'-replay.command', ' '.join(env+[str(self.roles['replay']),'specialize','qwen-prefill-boundary-check','replay','--report',str(p),'--output',str(self.root/(stem+'-replay.json'))])+'\n')
        self.put('kernel.log','========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n')
        self.put('kernel.coverage.log','synthetic memcheck stdout\n')
        self.put('kernel.dump','========= Launch #1 instrumented\n=========   Kernel: kernel_A\n========= ERROR SUMMARY: 0 errors\n')
        self.put('kernel.coverage','kernel_A 1\n'); self.refresh()

    def refresh(self):
        self.put('SHA256SUMS', ''.join(f.reuse.file_hash(p)+'  '+str(p.relative_to(self.root))+'\n' for p in sorted(self.root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'))

    def test_synthetic_inventory_has_no_approval(self):
        value = f.inventory(self.root, self.manifest)
        self.assertFalse(value['native_qualification']); self.assertFalse(value['independently_reviewed'])
        self.assertNotIn('passed',value)
        self.assertEqual(value['observations'][0]['observed'], {'kernel_A':[1]})
        for role in ('script', 'collector', 'policy', 'supervisor'):
            self.assertEqual(value['collector_input_roles'][role], dict(path=str(self.roles[role]),
                sha256=f.reuse.file_hash(self.roles[role])))
        out = self.base/'new.json'
        self.assertEqual(f.main(['producer',str(self.root),str(self.manifest),str(out)]),0)
        self.assertEqual(f.main(['producer',str(self.root),str(self.manifest),str(out)]),1)

    def test_rejects_mutations_even_with_fresh_collection_checksums(self):
        changes = [('family-plan.tsv','kernel\tkernel\t0\t-\nkernel\tkernel\t0\t-\n'),
            ('family-plan.tsv','kernel\tkernel\t1\t-\n'), ('completed-families.txt',''),
            ('kernel.exit','3\n'), ('kernel.coverage.exit','124\n'), ('kernel-replay.exit','1\n'),
            ('collector-status.txt','original_exit=0\npostcheck_failed=1\nfinal_exit=2\n'),
            ('kernel.coverage','kernel_A 2\n'), ('kernel.coverage','kernel_A 1\nkernel_A 1\n'),
            ('kernel.dump','========= Launch #1 instrumented\n========= Kernel: kernel_A\n========= Launch #1 instrumented\n========= Kernel: kernel_B\n========= ERROR SUMMARY: 0 errors\n'),
            ('kernel.dump','========= Launch #1 instrumented\n'), ('kernel.dump','========= Launch #1 instrumented\n========= Kernel: other\n========= ERROR SUMMARY: 0 errors\n'),
            ('kernel.command','env wrong command\n'),('kernel-replay.command','env wrong replay\n'),
            ('kernel-replay.json',{}), ('kernel.environment.json',dict(self.env,MESH_SPECIALIZE_GDN_CANONICAL_INPUT='on')),
            ('effective-environment.txt','MESH_SPECIALIZE_GDN_CANONICAL_INPUT=on\n')]
        for name, value in changes:
            with self.subTest(name=name,value=value):
                original=(self.root/name).read_bytes(); self.put(name,value); self.refresh()
                with self.assertRaises((f.c.Invalid,ValueError,KeyError)): f.inventory(self.root,self.manifest)
                (self.root/name).write_bytes(original); self.refresh()

    def test_fourteen_roles_required_without_legacy_twelve_waiver(self):
        rows = self.manifest.read_text().splitlines()
        self.manifest.write_text('\n'.join(rows[:12]) + '\n')
        with self.assertRaisesRegex(f.c.Invalid, 'ordered 14-input manifest'):
            f.inventory(self.root, self.manifest)

    def test_wrong_policy_rejected_even_with_updated_input_manifests(self):
        original = self.roles['policy'].read_bytes()
        for value in (None, {}, dict(schema='other', expectation='ordinary-exact-default-v1'),
                      dict(schema='ordinary-verify-policy-expectation-v1', expectation=None),
                      dict(schema='ordinary-verify-policy-expectation-v1', expectation='other'),
                      dict(schema='ordinary-verify-policy-expectation-v1', expectation='ordinary-exact-default-v1', extra=True)):
            with self.subTest(value=value):
                self.roles['policy'].write_text(json.dumps(value))
                manifest = ''.join(f.reuse.file_hash(p) + '  ' + str(p) + '\n' for p in self.roles.values())
                self.manifest.write_text(manifest)
                for name in ('expected-inputs.sha256', 'inputs-before.sha256', 'inputs-after.sha256'):
                    self.put(name, manifest)
                self.refresh()
                with self.assertRaisesRegex(f.c.Invalid, 'input policy expectation mismatch'):
                    f.inventory(self.root, self.manifest)
        self.roles['policy'].write_bytes(original)

    def test_stale_supervisor_or_collector_hash_rejected(self):
        for role in ('supervisor', 'collector', 'script'):
            with self.subTest(role=role):
                path = self.roles[role]; original = path.read_bytes()
                path.write_bytes(original + b'changed\n')
                with self.assertRaisesRegex(f.c.Invalid, 'checksum mismatch'):
                    f.inventory(self.root, self.manifest)
                path.write_bytes(original)

    def test_native_command_is_unwrapped_and_timeout_prefix_rejected(self):
        for stem in ('kernel', 'kernel.coverage', 'kernel-replay', 'kernel.coverage-replay'):
            with self.subTest(stem=stem):
                path = self.root / (stem + '.command'); original = path.read_bytes()
                path.write_bytes(b'timeout --kill-after=15s 7200 ' + original)
                self.refresh()
                with self.assertRaises(f.c.Invalid): f.inventory(self.root, self.manifest)
                path.write_bytes(original); self.refresh()

    def test_marker_hash_missing_and_symlink_rejected(self):
        path=self.root/'out-kernel/case-0000.json'; original=path.read_bytes()
        report=json.loads(original); del report['execution']['gdn_fusion_schedule']['canonical_input']['ordinary_verify_policy']
        self.put('out-kernel/case-0000.json',report); self.refresh()
        with self.assertRaises(f.c.Invalid): f.inventory(self.root,self.manifest)
        path.write_bytes(original); self.refresh(); self.put('kernel.coverage','kernel_A 2\n')
        with self.assertRaises(f.c.Invalid): f.inventory(self.root,self.manifest)
        self.put('kernel.coverage','kernel_A 1\n'); self.refresh()
        data=(self.root/'kernel.log').read_bytes(); (self.root/'kernel.log').unlink()
        with self.assertRaises(f.c.Invalid): f.inventory(self.root,self.manifest)
        outside=self.base/'outside'; outside.write_bytes(data); (self.root/'kernel.log').symlink_to(outside)
        with self.assertRaises(f.c.Invalid): f.inventory(self.root,self.manifest)


if __name__ == '__main__': unittest.main()
