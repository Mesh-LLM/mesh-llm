import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import unittest
from unittest.mock import patch

import test_check

spec = importlib.util.spec_from_file_location('reuse', Path(__file__).with_name('reuse.py'))
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)


class ReuseTest(unittest.TestCase):
    ref = test_check.CheckerTest.ref
    ref_json = test_check.CheckerTest.ref_json
    inputs = test_check.CheckerTest.inputs
    # These receipts and the replay executable are synthetic; never native acceptance.
    def setUp(self):
        test_check.CheckerTest.setUp(self)
        self.config['selectors'] = {'MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED': 'on'}
        replay = ('#!' + sys.executable + "\nimport hashlib,json,pathlib,sys\n"
                  "p=pathlib.Path(sys.argv[sys.argv.index('--report')+1]); out=pathlib.Path(sys.argv[-1])\n"
                  "out.write_text(json.dumps(dict(schema='prefill-boundary-replay-v1',input_report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),all_passed=True,error=None,claim='phase-b-evidence-only',comparator='mesh_specialize::kernels::prefill_boundary_check::compare::trials')))\n").encode()
        self.config['tools']['replay']['binary'] = self.ref('fake-replay', replay)
        (self.root / 'fake-replay').chmod(0o700)
        self.manifest['config'] = copy.deepcopy(self.config)
        self.families['config'] = copy.deepcopy(self.config)
        self.reuse_dir = self.root / 'reuse'; self.reuse_dir.mkdir()
        self.casefile = self.root / 'case'; self.casefile.write_text(json.dumps([self.case]))
        self.selectors = self.root / 'selectors'; self.selectors.write_text(json.dumps(self.config['selectors']))
        self.xml = self.root / 'gpu.xml'; self.xml.write_text('<nvidia_smi_log><driver_version>fixture</driver_version><cuda_version>fixture</cuda_version><gpu><uuid>fixture gpu</uuid><product_architecture>sm_120a</product_architecture></gpu></nvidia_smi_log>')
        self.family_list = self.root / 'list'; self.family_list.write_text('full_\ncapped_:1:3\n')
        self.environment = dict(self.config['selectors'], CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048', MESH_SPECIALIZE_KV_DTYPE='bf16', MESH_SPECIALIZE_DECODE_GRAPH='auto', MESH_SPECIALIZE_VERIFY_GRAPH='auto', MESH_SPECIALIZE_CANONICAL_TARGET='off')
        self.entries=[]
        for family,tag in zip(self.families['families'],['full_','capped_-s1-c3']):
            family['tag']=tag
            reportdir=self.reuse_dir/('out-'+tag); reportdir.mkdir()
            reportdir.joinpath('case-0000.json').write_text(json.dumps(self.report))
            family['receipt']=self.absolute_ref(reportdir/'case-0000.json')
            raw=self.reuse_dir/(tag+'.dump'); raw.write_text(''.join(f'========= Launch #{ordinal}\n=========   Kernel: {name}\n' for name, ordinals in family['observed'].items() for ordinal in ordinals)); family['raw_dump']=self.absolute_ref(raw)
            log=self.reuse_dir/(tag+'.log'); log.write_text('========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n'); family['log']=self.absolute_ref(log)
            opts=[] if family['count'] is None else ['--launch-skip',str(family['skip']),'--launch-count',str(family['count'])]
            x=str(self.root/'binary'); prompt=str(self.root/'prompt'); case=str(self.casefile)
            native=[x,'specialize','qwen-prefill-boundary-check','--artifact',x,'--tokens','@'+prompt,'--ptx',x,'--device','0','--cases',case,'--output',str(reportdir)]
            env=['env']+[k+'='+v for k,v in self.environment.items()]
            for key,tool,flags in [('race_command','racecheck',['--error-exitcode','3']),('coverage_command','memcheck',['--dump-kernel-launches','--print-limit','0','--show-backtrace','no','--log-file',str(raw)])]:
                path=self.reuse_dir/(tag+('.command' if key=='race_command' else '.coverage.command'))
                path.write_text(shlex.join(env+[x,'--tool',tool,'--kernel-name','kns='+family['filter'],*opts,*flags,*native])+'\n')
                family[key]=self.absolute_ref(path)
            (self.reuse_dir/(tag+'.coverage')).write_text(''.join(f'{name} {len(ids)}\n' for name,ids in family['observed'].items()))
            ent={'tag':tag}
            for key,value in [('race_status','0\n'),('coverage_status','0\n'),('environment',json.dumps(self.environment)),('review','Reviewed original command, raw dump, SASS and trace fixture.\n')]:
                f=self.reuse_dir/(tag+'.'+key); f.write_text(value); ent[key]=self.absolute_ref(f)
            self.entries.append(ent)
        self.refresh()

    def absolute_ref(self,path):
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

    def refresh(self):
        config,manifest,receipts=self.inputs()
        root={'schema':'racecheck-selector-reuse-v1','config':self.absolute_ref(config),'manifest':self.absolute_ref(manifest),'receipts':self.absolute_ref(receipts),'families':self.entries}
        (self.reuse_dir/'reuse.json').write_text(json.dumps(root))
        b=str(self.root/'binary')
        self.args=[str(self.reuse_dir),str(config),str(manifest),str(receipts),str(self.casefile),str(self.selectors),b,b,b,str(self.root/'prompt'),b,b,b,str(self.root/'fake-replay'),str(self.xml),str(self.family_list),'off','bf16','auto']

    def test_policy_reuse_rejected_before_empty_selector_admission(self):
        self.config['selectors'] = {}
        self.config['ordinary_verify_policy_expectation'] = 'ordinary-exact-default-v1'
        self.manifest['config'] = copy.deepcopy(self.config)
        self.families['config'] = copy.deepcopy(self.config)
        self.selectors.write_text('{}')
        self.refresh()
        with self.assertRaisesRegex(reuse.c.Invalid, 'ordinary verify policy reuse unsupported'):
            reuse.validate(self.args)

    def test_all_launched_v2_reuse_is_explicitly_rejected(self):
        self.manifest.update(schema='racecheck-coverage-v2', obligation_rule='all-launched-full-v1')
        self.refresh()
        with self.assertRaises(reuse.c.Invalid):
            reuse.validate(self.args)

    def test_null_policy_keeps_legacy_selector_reuse_contract(self):
        self.config['ordinary_verify_policy_expectation'] = None
        self.manifest['config'] = copy.deepcopy(self.config)
        self.families['config'] = copy.deepcopy(self.config)
        self.refresh()
        reuse.validate(self.args)

    def test_selector_bound_reuse_and_adversaries(self):
        reuse.validate(self.args)
        scenarios=[('selector',lambda: self.selectors.write_text('{}')),
                   ('case',lambda: self.casefile.write_text('[]')),
                   ('gpu',lambda: self.xml.write_text('<bad/>')),
                   ('coverage',lambda: (self.reuse_dir/'full_.coverage').write_text('full_kernel 1\n')),
                   ('status',lambda: (self.reuse_dir/'full_.race_status').write_text('1\n')),
                   ('review',lambda: (self.reuse_dir/'full_.review').unlink()),
                   ('raw',lambda: (self.reuse_dir/'full_.dump').write_text('changed')),
                   ('receipt',lambda: (self.reuse_dir/'out-full_'/'case-0000.json').write_text('{}')),
                   ('tool',lambda: (self.root/'fake-replay').write_text('changed')),
                   ('model',lambda: self.args.__setitem__(8,str(self.casefile))),
                   ('prompt',lambda: self.args.__setitem__(9,str(self.casefile))),
                   ('xtask',lambda: self.args.__setitem__(6,str(self.casefile))),
                   ('ptx',lambda: self.args.__setitem__(7,str(self.casefile))),
                   ('sanitizer',lambda: self.args.__setitem__(10,str(self.casefile))),
                   ('profiler',lambda: self.args.__setitem__(11,str(self.casefile))),
                   ('disassembler',lambda: self.args.__setitem__(12,str(self.casefile))),
                   ('kv',lambda: self.args.__setitem__(17,'fp8')),
                   ('graph',lambda: self.args.__setitem__(18,'off')),
                   ('canonical',lambda: self.args.__setitem__(16,'on')),
                   ('missing status',lambda: (self.reuse_dir/'full_.coverage_status').unlink()),
                   ('missing environment',lambda: (self.reuse_dir/'full_.environment').unlink()),
                   ('missing state',lambda: (self.reuse_dir/'out-full_'/'case-0000.json').unlink()),
                   ('stale generic proof',lambda: (self.root/'manifest').write_text('{}')),
                   ('partial family set',lambda: self.family_list.write_text('full_\n')),
                   ('command',lambda: (self.reuse_dir/'full_.command').write_text('altered')),
                   ('log',lambda: (self.reuse_dir/'full_.log').write_text('altered'))]
        for name, mutate in scenarios:
            with self.subTest(name=name):
                self.tearDown(); self.doCleanups(); self.setUp(); mutate()
                with self.assertRaises((reuse.c.Invalid,OSError,ValueError,KeyError)): reuse.validate(self.args)

    def test_gpu_observation_is_frozen_without_binding_volatile_xml(self):
        first = reuse.validate(self.args)
        self.assertEqual(first['gpu'], self.config['gpu'])
        self.xml.write_text(self.xml.read_text().replace('</gpu>', '<temperature>42</temperature></gpu>'))
        second = reuse.validate(self.args)
        self.assertEqual(first, second)
        real_validate = reuse.c.validate
        def mutate_identity(*args):
            verdict = real_validate(*args)
            self.xml.write_text(self.xml.read_text().replace('42', '43'))
            return verdict
        with patch.object(reuse.c, 'validate', side_effect=mutate_identity):
            with self.assertRaisesRegex(reuse.c.Invalid, 'GPU identity observation changed'):
                reuse.validate(self.args)

    def test_validator_and_checker_hashes_are_rechecked(self):
        real_hash = reuse.file_hash
        for target, index in ((Path(reuse.__file__), 'validator'), (Path(reuse.c.__file__), 'checker')):
            count = 0
            def changed(path):
                nonlocal count
                if Path(path) == target:
                    count += 1
                    if count == 2: return '0' * 64
                return real_hash(path)
            with self.subTest(source=index), patch.object(reuse, 'file_hash', side_effect=changed):
                with self.assertRaisesRegex(reuse.c.Invalid, 'validator code changed'):
                    reuse.validate(self.args)

    def test_coherent_four_selector_profile(self):
        self.config['selectors'] = {k: 'on' for k in (
            'MESH_SPECIALIZE_GDN_CANONICAL_INPUT', 'MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT',
            'MESH_SPECIALIZE_GDN_VERIFY_MLP', 'MESH_SPECIALIZE_GDN_VERIFY_ATTENTION')}
        self.manifest['config'] = copy.deepcopy(self.config)
        self.families['config'] = copy.deepcopy(self.config)
        self.selectors.write_text(json.dumps(self.config['selectors']))
        for entry in self.entries:
            tag = entry['tag']
            envpath = self.reuse_dir / (tag + '.environment')
            env = dict(self.environment)
            del env['MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED']
            env.update(self.config['selectors'])
            envpath.write_text(json.dumps(env)); entry['environment'] = self.absolute_ref(envpath)
            family = next(item for item in self.families['families'] if item['tag'] == tag)
            for key in ('race_command', 'coverage_command'):
                cmd = Path(family[key]['path'])
                words = shlex.split(cmd.read_text())
                words.remove('MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=on')
                words[1:1] = [k+'='+v for k,v in self.config['selectors'].items()]
                cmd.write_text(shlex.join(words)+'\n'); family[key] = self.absolute_ref(cmd)
        self.refresh(); reuse.validate(self.args)

    def test_partial_canonical_profile_rejected(self):
        self.config['selectors'] = {'MESH_SPECIALIZE_GDN_CANONICAL_INPUT': 'on'}
        self.manifest['config'] = copy.deepcopy(self.config)
        self.families['config'] = copy.deepcopy(self.config)
        self.selectors.write_text(json.dumps(self.config['selectors']))
        self.refresh()
        with self.assertRaises(reuse.c.Invalid) as failure: reuse.validate(self.args)
        self.assertIn('partial or incoherent', str(failure.exception))

    def test_command_and_raw_transcription_adversaries(self):
        family = self.families['families'][0]
        path = self.reuse_dir / 'full_.command'
        args = (str(path), 'racecheck', family, self.config, str(self.root/'binary'),
                str(self.root/'binary'), str(self.root/'binary'), str(self.root/'prompt'),
                str(self.root/'binary'), self.root)
        reuse.command(*args)
        original = path.read_text()
        for mutation in (original.replace('kns=full_', 'kns=wrong'),
                         original.replace('MESH_SPECIALIZE_CANONICAL_TARGET=off', 'MESH_SPECIALIZE_CANONICAL_TARGET=on'),
                         original.replace('env ', 'env MESH_SPECIALIZE_UNREVIEWED=on ', 1),
                         original.replace(' --device 0 ', ' --device 1 '),
                         original.replace(' --output ', ' --unexpected x --output ')):
            path.write_text(mutation)
            with self.assertRaises(reuse.c.Invalid): reuse.command(*args)
        raw = self.reuse_dir / 'full_.dump'
        self.assertEqual(reuse.raw_observed(raw), family['observed'])
        raw.write_text('========= Launch #1 filtered\n=========   Kernel: full_kernel\n')
        with self.assertRaises(reuse.c.Invalid): reuse.raw_observed(raw)
        raw.write_text('========= Launch #1\n=========   Kernel: full_kernel\n========= Launch #3\n')
        with self.assertRaises(reuse.c.Invalid): reuse.raw_observed(raw)

    def test_full_checker_rejects_tampered_state_with_fake_replay(self):
        # The fake replay deliberately checks a bound marker; never native acceptance.
        replay_path = self.root / 'fake-replay'
        marker = self.root / 'state-marker'; marker.write_text('intact')
        executable = ('#!' + sys.executable + "\nimport hashlib,json,pathlib,sys\n"
                      "assert pathlib.Path(" + repr(str(marker)) + ").read_text() == 'intact'\n"
                      "p=pathlib.Path(sys.argv[sys.argv.index('--report')+1]); out=pathlib.Path(sys.argv[-1])\n"
                      "out.write_text(json.dumps(dict(schema='prefill-boundary-replay-v1',input_report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),all_passed=True,error=None,claim='phase-b-evidence-only',comparator='mesh_specialize::kernels::prefill_boundary_check::compare::trials')))\n")
        replay_path.write_text(executable); replay_path.chmod(0o700)
        self.config['tools']['replay']['binary'] = self.absolute_ref(replay_path)
        self.manifest['config'] = copy.deepcopy(self.config); self.families['config'] = copy.deepcopy(self.config)
        self.refresh(); reuse.validate(self.args)
        marker.write_text('tampered')
        with self.assertRaises(reuse.c.Invalid): reuse.validate(self.args)

    def test_legacy_marker_cannot_substitute_for_reuse_proof(self):
        (self.reuse_dir/'reuse.json').unlink(); (self.reuse_dir/'full_.done').write_text('0')
        with self.assertRaises(OSError): reuse.validate(self.args)


if __name__ == '__main__': unittest.main()
