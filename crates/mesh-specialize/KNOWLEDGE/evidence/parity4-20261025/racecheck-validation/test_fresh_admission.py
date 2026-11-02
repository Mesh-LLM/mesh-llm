"""Synthetic collection and fake replay only; no native qualification evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import test_fresh_family_inventory as collection_tests

spec = importlib.util.spec_from_file_location('fresh_admission_tested', Path(__file__).with_name('fresh_admission.py'))
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)


class AdmissionTest(unittest.TestCase):
    def ref(self, path): return dict(path=str(path), sha256=a.reuse.file_hash(path))

    def put(self, name, value):
        path=self.base/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value)); return self.ref(path)

    def setUp(self):
        self.fixture=collection_tests.InventoryTest('test_synthetic_inventory_has_no_approval'); self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f=self.fixture; self.base=f.base; self.root=f.root
        calls=self.base/'replay-calls'
        script=('#!'+sys.executable+'\nimport hashlib,json,pathlib,sys\n'
            'p=pathlib.Path(sys.argv[sys.argv.index("--report")+1])\n'
            'pathlib.Path('+repr(str(calls))+').open("a").write(str(p)+"\\n")\n'
            'v=dict(schema="prefill-boundary-replay-v1",input_report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),'
            'all_passed=True,error=None,claim="phase-b-evidence-only",comparator="mesh_specialize::kernels::prefill_boundary_check::compare::trials")\n'
            'pathlib.Path(sys.argv[-1]).write_text(json.dumps(v))\n')
        f.roles['replay'].write_text(script); f.roles['replay'].chmod(0o700)
        gpu='<nvidia_smi_log><driver_version>fixture</driver_version><cuda_version>fixture</cuda_version><gpu><uuid>fixture</uuid><product_architecture>sm_120a</product_architecture></gpu></nvidia_smi_log>'
        f.put('gpu-identity.log',gpu); current_gpu=self.base/'current-gpu.xml';current_gpu.write_text(gpu)
        self.refresh_collection()
        self.current=dict(inputs={k:self.ref(f.roles[k]) for k in ('xtask','ptx','model','prompt')},
            tools={k:self.ref(f.roles[k] if k in f.roles else f.roles['sanitizer']) for k in ('sanitizer','profiler','disassembler','replay')},
            gpu_identity=self.ref(current_gpu), kv='bf16',graph='off',case=json.loads((self.root/'cases.json').read_text())[0],
            selectors={},ordinary_verify_policy_expectation=a.POLICY)
        config=dict(schema='racecheck-config-v1',scope='boundary-2049',**{k:self.current[k] for k in ('kv','graph','case','selectors','inputs','ordinary_verify_policy_expectation')},
            tools={k:dict(version='fixture',binary=v) for k,v in self.current['tools'].items()},gpu=a.gpu_identity(current_gpu),
            environment=dict(execution='stream',stream_max_rows=2048,canonical_target='off',decode_graph='off',verify_graph='off'))
        launch=dict(ordinal=1,shape='fixture',classes=['fixture'])
        manifest=dict(schema='racecheck-coverage-v2',obligation_rule=a.RULE,config=config,
            symbols=[dict(name='kernel_A',shared=None,mode='full',witnesses=[],launches=[launch])],
            trace=self.put('trace',{'fixture':True}),sass=self.put('sass',{'fixture':True}),
            trace_inventory=self.put('trace-inventory',{'kernel_A':[launch]}),sass_inventory=self.put('sass-inventory',{'kernel_A':None}))
        family=dict(tag='kernel',filter='kernel',skip=0,count=None,race_exit=0,coverage_exit=0,observed={'kernel_A':[1]},
            receipt=self.ref(self.root/'out-kernel/case-0000.json'),log=self.ref(self.root/'kernel.log'),
            race_command=self.ref(self.root/'kernel.command'),coverage_command=self.ref(self.root/'kernel.coverage.command'),
            raw_dump=self.ref(self.root/'kernel.dump'),dump=self.put('dump',dict(filter='kernel',skip=0,count=None,observed={'kernel_A':[1]})))
        self.request=dict(schema='fresh-default-racecheck-admission-request-v1',collection=str(self.root),
            input_digest_manifest=self.ref(f.manifest),config=self.put('config',config),manifest=self.put('manifest',manifest),
            families=self.put('families',dict(schema='racecheck-families-v1',config=config,families=[family])),current=self.current)
        product=self.base/'build/product';product.mkdir(parents=True)
        archive=self.base/'build/freeze-provenance/source.tar';archive.parent.mkdir()
        archive.write_bytes(b'synthetic copied archive, not native proof')
        identity=dict(schema='new-current-product-source-v1',base_revision='a'*40,source_revision='a'*40,
            dirty_selected_bytes=False,selected_listing_sha256='b'*64,source_tree_sha256='c'*64,
            source_archive_sha256=a.reuse.file_hash(archive),executable_sha256=self.current['inputs']['xtask']['sha256'],
            ptx_sha256=self.current['inputs']['ptx']['sha256'],historical_v7_v8_build_claim=False,product_root=str(product),
            ptx_input=str(f.roles['ptx']),freeze_checksum_receipt_sha256='d'*64,build_target_directory=str(self.base/'target'),
            host_build='just specialize-tools-build',ptx_build='NOT_RUN: supplied existing PTX',
            external_gaps=['synthetic source/build receipts; not native qualification'])
        ip=self.put('build/product/build-identity.json',identity)
        for n in ('build','postcheck','wrapper'): (product.parent/(n+'.exit')).write_text('0\n')
        receipt=product/'SHA256SUMS'
        receipt.write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in
            (ip,self.ref(archive),*self.current['inputs'].values(),*[self.ref(product.parent/(n+'.exit')) for n in ('build','postcheck','wrapper')])))
        self.request.update(product_identity=ip,product_source_archive=self.ref(archive),product_build_receipt=self.ref(receipt))
        self.review=dict(schema='fresh-default-racecheck-review-v1',decision='approve-all-launched-full-v1',reviewer='synthetic fixture reviewer',
            bindings={k:self.request[k] for k in ('input_digest_manifest','config','manifest','families','product_identity','product_source_archive','product_build_receipt')},
            derivers={k:self.ref(p) for k,p in dict(admission=Path(a.__file__),checker=Path(a.c.__file__),reuse=Path(a.reuse.__file__),family_inventory=Path(a.fi.__file__)).items()},
            evidence={k:self.put(k,{'synthetic':True}) for k in ('trace_global_ordinal_alignment','driver_image_binding','sanitizer_support')},
            limitations=['synthetic fixtures and fake replay; not qualification'])
        self.review['derivers'].update({k:self.ref(f.roles[v]) for k,v in dict(collector_script='script',collector_support='collector',supervisor='supervisor',runner='runner').items()})
        self.review['derivers']['product_builder']=self.put('product-builder.py',{'synthetic':True})
        self.refresh()

    def refresh_collection(self):
        f=self.fixture
        f.manifest.write_text(''.join(a.reuse.file_hash(p)+'  '+str(p)+'\n' for p in f.roles.values()))
        for n in ('expected-inputs.sha256','inputs-before.sha256','inputs-after.sha256'):f.put(n,f.manifest.read_text())
        f.refresh()

    def refresh(self):
        self.review['bindings']['collection_checksums']=self.ref(self.root/'SHA256SUMS')
        self.request['review']=self.put('review.json',self.review)
        self.path=self.base/'request.json';self.path.write_text(json.dumps(self.request))

    def reseal_sidecars(self):
        for name in ('config','manifest','families'):
            self.request[name]=self.ref(Path(self.request[name]['path']))
            self.review['bindings'][name]=self.request[name]
        self.request['input_digest_manifest']=self.ref(self.fixture.manifest)
        self.review['bindings']['input_digest_manifest']=self.request['input_digest_manifest']
        self.refresh()

    def update_report(self, folder, change):
        path=self.root/folder/'case-0000.json';report=json.loads(path.read_bytes());change(report)
        path.write_text(json.dumps(report))
        stem='kernel' if folder=='out-kernel' else 'kernel.coverage'
        verdict=self.root/(stem+'-replay.json');value=json.loads(verdict.read_bytes())
        value['input_report_sha256']=a.reuse.file_hash(path);verdict.write_text(json.dumps(value))
        if folder=='out-kernel':
            path=Path(self.request['families']['path']);families=json.loads(path.read_bytes())
            families['families'][0]['receipt']=self.ref(self.root/folder/'case-0000.json');path.write_text(json.dumps(families))
        self.fixture.refresh();self.reseal_sidecars()

    def test_synthetic_success_replays_both_and_cli_preserves_origin(self):
        result=a.validate(self.path)
        self.assertEqual(result['validation_exit_code'],0)
        self.assertFalse(result['execution_in_this_run']);self.assertEqual(result['evidence_origin'],'precollected-native')
        self.assertTrue(result['replay_executed_in_this_validation']);self.assertFalse(result['coverage']['isa_proof'])
        self.assertEqual(len((self.base/'replay-calls').read_text().splitlines()),2)
        self.assertNotIn('native_qualification',result)
        out=self.base/'admitted.json'
        self.assertEqual(a.main(['admit',str(self.path),str(out)]),0)
        self.assertEqual(a.main(['admit',str(self.path),str(out)]),2)
        self.assertEqual(a.main(['admit',str(self.path),str(self.root/'new.json')]),2)

    def test_request_hash_policy_gpu_tool_and_source_negatives(self):
        original=copy.deepcopy(self.request)
        for change in ('review','product','policy','selectors','gpu','tool','source','unknown'):
            self.request=copy.deepcopy(original)
            if change in ('review','product'):self.request['review' if change=='review' else 'product_identity']['sha256']='0'*64
            elif change=='policy':self.request['current']['ordinary_verify_policy_expectation']='other'
            elif change=='selectors':self.request['current']['selectors']={'MESH_SPECIALIZE_GDN_CANONICAL_INPUT':'on'}
            elif change=='gpu':
                p=self.base/'wrong-gpu.xml';p.write_text((self.base/'current-gpu.xml').read_text().replace('<uuid>fixture','<uuid>different'))
                self.request['current']['gpu_identity']=self.ref(p)
            elif change=='tool':self.request['current']['tools']['profiler']=self.request['current']['inputs']['prompt']
            elif change=='source':self.request['product_source_archive']['sha256']='0'*64
            else:self.request['unknown']=True
            self.path.write_text(json.dumps(self.request))
            with self.subTest(change=change),self.assertRaises((a.c.Invalid,ValueError)):a.validate(self.path)

    def test_source_only_identity_is_not_merged_build_identity(self):
        path=Path(self.request['product_identity']['path']);merged=json.loads(path.read_bytes())
        source={k:merged[k] for k in a.SOURCE_FIELDS};path.write_text(json.dumps(source))
        self.request['product_identity']=self.ref(path);self.review['bindings']['product_identity']=self.request['product_identity'];self.refresh()
        with self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_original_failure_and_missing_false_unknown_launch(self):
        status=self.root/'kernel.exit';status.write_text('1\n');self.fixture.refresh();self.refresh()
        with self.assertRaises(a.c.Invalid):a.validate(self.path)
        status.write_text('0\n');self.fixture.refresh();self.refresh()
        manifest=json.loads(Path(self.request['manifest']['path']).read_text())
        for shared in (False,None):
            manifest['symbols'][0].update(shared=shared,launches=[dict(ordinal=2,shape='fixture',classes=['fixture'])])
            manifest['trace_inventory']=self.put('trace-inventory',{'kernel_A':manifest['symbols'][0]['launches']})
            manifest['sass_inventory']=self.put('sass-inventory',{'kernel_A':shared})
            self.request['manifest']=self.put('manifest',manifest);self.review['bindings']['manifest']=self.request['manifest'];self.refresh()
            with self.subTest(shared=shared),self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_empty_review_document_and_unchanged_comfy_true_rejected(self):
        key='sanitizer_support';path=Path(self.review['evidence'][key]['path']);data=path.read_bytes();path.write_bytes(b'')
        self.review['evidence'][key]=self.ref(path);self.refresh()
        with self.assertRaises(a.c.Invalid):a.validate(self.path)
        path.write_bytes(data);self.review['evidence'][key]=self.ref(path)
        for phase in ('before','after'):(self.root/('comfy-'+phase+'.txt')).write_text('true\n')
        self.fixture.refresh();self.refresh()
        with self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_stale_native_marker_rejected_after_report_and_replay_resealed(self):
        def stale(report):
            report['execution']['gdn_fusion_schedule']['canonical_input']['ordinary_verify_policy']['source']='explicit-selectors'
        self.update_report('out-kernel',stale)
        with self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_missing_coverage_marker_rejected_after_resealing(self):
        def missing(report):
            del report['execution']['gdn_fusion_schedule']['canonical_input']['ordinary_verify_policy']
        self.update_report('cov-kernel',missing)
        with self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_actual_replay_exit_seven_and_structured_timeout(self):
        replay=self.fixture.roles['replay']
        replay.write_text('#!'+sys.executable+'\nimport sys\nprint("fixture replay exit7",file=sys.stderr)\nsys.exit(7)\n')
        self.refresh_collection();self.current['tools']['replay']=self.ref(replay)
        for name in ('config','manifest','families'):
            path=Path(self.request[name]['path']);value=json.loads(path.read_bytes())
            cfg=value if name=='config' else value['config'];cfg['tools']['replay']['binary']=self.ref(replay)
            path.write_text(json.dumps(value))
        self.reseal_sidecars()
        out=self.base/'failed-replay.json';self.assertEqual(a.main(['admit',str(self.path),str(out)]),1)
        self.assertEqual(json.loads(out.read_bytes())['validation_exit_code'],1)
        with patch.object(a.c,'receipt',side_effect=subprocess.TimeoutExpired('fixture-replay',1800)):
            out=self.base/'timeout.json';self.assertEqual(a.main(['admit',str(self.path),str(out)]),1)
            self.assertEqual(json.loads(out.read_bytes())['validation_exit_code'],1)

    def test_current_tool_bytes_changed_even_after_resealing_config_refs(self):
        tool=self.fixture.roles['sanitizer'];tool.write_text('changed tool bytes\n');changed=self.ref(tool)
        for name in ('sanitizer','profiler','disassembler'):self.current['tools'][name]=changed
        for name in ('config','manifest','families'):
            path=Path(self.request[name]['path']);value=json.loads(path.read_bytes());cfg=value if name=='config' else value['config']
            for role in ('sanitizer','profiler','disassembler'):cfg['tools'][role]['binary']=changed
            path.write_text(json.dumps(value))
        self.reseal_sidecars()
        with self.assertRaises(a.c.Invalid):a.validate(self.path)

    def test_mutation_after_real_checker_rejects_review_source_snapshot_and_gpu(self):
        data=b'actual tracked fixture state'
        digest=a.hashlib.sha256(data).hexdigest()
        snapshot=self.root/(digest+'-chunk');snapshot.write_bytes(data);snapshot.chmod(0o444)
        manifest=json.dumps([dict(bytes=len(data),sha256=digest)]).encode()
        blob=self.root/(a.hashlib.sha256(manifest).hexdigest()+'-manifest.json')
        blob.write_bytes(manifest);blob.chmod(0o444)
        def add_snapshot(report):report['run']['snapshot']=dict(path=str(blob),bytes=len(data),sha256=digest)
        self.update_report('out-kernel',add_snapshot)
        original=a.c.validate
        for victim in (Path(self.request['review']['path']),Path(self.request['product_source_archive']['path']),snapshot,
                       self.base/'current-gpu.xml',self.root/'gpu-identity.log'):
            saved=victim.read_bytes()
            def altered(*args):
                verdict=original(*args);victim.chmod(0o644);victim.write_bytes(saved+b'changed after real checker\n');return verdict
            with self.subTest(victim=str(victim)),patch.object(a.c,'validate',side_effect=altered):
                with self.assertRaises(a.c.Invalid):a.validate(self.path)
            victim.write_bytes(saved)
            if victim==snapshot:victim.chmod(0o444)

    def test_chunked_blob_checks_manifest_chunks_and_aggregate(self):
        data=b'x'*(512*1024)+b'tail'
        rows=[]
        for first in range(0,len(data),512*1024):
            part=data[first:first+512*1024];digest=a.hashlib.sha256(part).hexdigest()
            path=self.base/(digest+'-chunk');path.write_bytes(part);path.chmod(0o444)
            rows.append(dict(bytes=len(part),sha256=digest))
        raw=json.dumps(rows).encode();path=self.base/(a.hashlib.sha256(raw).hexdigest()+'-manifest.json')
        path.write_bytes(raw);path.chmod(0o444)
        value=dict(path=str(path),bytes=len(data),sha256=a.hashlib.sha256(data).hexdigest())
        a.Inputs().nested(value,self.base)
        with self.assertRaises(a.c.Invalid):a.Inputs().nested(dict(value,path=path.name),self.base)
        for changed in (dict(value,bytes=1),dict(value,sha256='0'*64)):
            with self.assertRaises(a.c.Invalid):a.Inputs().nested(changed,self.base)
        chunk=self.base/(rows[-1]['sha256']+'-chunk')
        chunk.chmod(0o644)
        with self.assertRaises(a.c.Invalid):a.Inputs().nested(value,self.base)
        chunk.write_bytes(b'FAIL');chunk.chmod(0o444)
        with self.assertRaises(a.c.Invalid):a.Inputs().nested(value,self.base)

    def test_blob_metadata_change_after_checker_is_rejected(self):
        data=b'immutable state';digest=a.hashlib.sha256(data).hexdigest()
        chunk=self.root/(digest+'-chunk');chunk.write_bytes(data);chunk.chmod(0o444)
        raw=json.dumps([dict(bytes=len(data),sha256=digest)]).encode()
        manifest=self.root/(a.hashlib.sha256(raw).hexdigest()+'-manifest.json')
        manifest.write_bytes(raw);manifest.chmod(0o444)
        def add_snapshot(report):report['run']['snapshot']=dict(path=str(manifest),bytes=len(data),sha256=digest)
        self.update_report('out-kernel',add_snapshot)
        original=a.c.validate
        for victim in (manifest,chunk):
            def altered(*args):
                result=original(*args);victim.chmod(0o644);return result
            with self.subTest(path=str(victim)),patch.object(a.c,'validate',side_effect=altered):
                with self.assertRaises(a.c.Invalid):a.validate(self.path)
            victim.chmod(0o444)


if __name__=='__main__':unittest.main()
