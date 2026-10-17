# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 finalize.py NEW_ROOT
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
base = Path('/home/ndizazzo/dev/mesh/worktrees')
original = base/'target-recovery-20261017.r2ZjmM'
eager = base/'target-recovery-eager-20261017.5WSFKJ'
bundle = base/'native-request-20261017.trou4P'

def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

before = json.loads((root/'preservation-before.json').read_text())
after = {label:{name:digest(receipt/name) for name in before[label]} for label,receipt in [('original',original),('eager',eager)]}
(root/'preservation-after.json').write_text(json.dumps(after,indent=2)+'\n')
assert before == after
inputs = json.loads((bundle/'candidate-inputs.json').read_text())
differences = [name for name,expected in inputs.items() if digest(bundle/'candidate'/name) != expected]
(root/'source-after.json').write_text(json.dumps({'files':len(inputs),'differences':differences},indent=2)+'\n')
assert not differences
prior = json.loads((eager/'depth1-off.json').read_text())
current = json.loads((root/'depth1-fused.json').read_text())
old_inv = json.loads((root/'eager-invocation.json').read_text())
new_inv = json.loads((root/'depth1-fused.invocation.json').read_text())
delta = {key:{'eager':old_inv['env'].get(key),'fused':new_inv['env'].get(key)} for key in old_inv['env'].keys()|new_inv['env'].keys() if old_inv['env'].get(key)!=new_inv['env'].get(key)}
assert delta == {'MESH_SPECIALIZE_VERIFY_FUSED_GDN':{'eager':None,'fused':'on'}}
assert old_inv['argv'][:-1] == new_inv['argv'][:-1]
assert old_inv['cwd'] == new_inv['cwd'] and old_inv['derived_capacity'] == new_inv['derived_capacity'] == 108
comparisons = []
for accepted in range(2):
    old = prior['cases'][accepted]; new = current['cases'][accepted]
    arrays = {}
    for label,left,right in [('replay',old['mismatched_regions'],new['mismatched_regions']),('fold',old['fold']['mismatched_regions'],new['fold']['mismatched_regions'])]:
        arrays[label] = {'eager':left,'fused':right,'exact_array_equal':left==right,'added':[item for item in right if item not in left],'removed':[item for item in left if item not in right]}
    comparisons.append({'accepted':accepted,'eager_case':old,'fused_case':new,'changed_fields':[key for key in old.keys()|new.keys() if old.get(key)!=new.get(key)],'region_arrays':arrays})
result = {'status':'PASS' if current['all_passed'] is True else 'FAIL','environment_delta':delta,'original_43_and_eager_48_unchanged':before==after,'cases':comparisons,'top_level_changes':{key:{'eager':prior.get(key),'fused':current.get(key)} for key in prior.keys()|current.keys() if prior.get(key)!=current.get(key) and key not in ['cases','stream_forward']},'stream_forward_changes':{key:{'eager':prior['stream_forward'].get(key),'fused':current['stream_forward'].get(key)} for key in prior['stream_forward'].keys()|current['stream_forward'].keys() if prior['stream_forward'].get(key)!=current['stream_forward'].get(key)},'actual_graphs':{key:current['stream_forward'][key] for key in ['decode_graph','verify_graph']},'fusion_report':current['stream_forward']['gdn_fusion_schedule'],'native_mtp_admitted':False,'timing_claim':False,'root_cause_claim':False}
assert result['actual_graphs']=={'decode_graph':{'mode':'off'},'verify_graph':{'mode':'off'}}
(root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
old_fusion = prior['stream_forward']['gdn_fusion_schedule']
new_fusion = current['stream_forward']['gdn_fusion_schedule']
selector = {'environment_delta':delta,'eager_report_sha256':digest(eager/'depth1-off.json'),'fused_report_sha256':digest(root/'depth1-fused.json'),'selected_norm_gating_eager':old_fusion['selected_norm_gating'],'selected_norm_gating_fused':new_fusion['selected_norm_gating'],'additional_host_selections':new_fusion['selected_norm_gating']-old_fusion['selected_norm_gating'],'selected_conv_unchanged':new_fusion['selected_conv']==old_fusion['selected_conv'],'resolved':new_fusion['norm_gating_handle_resolved'],'source_binding':json.loads((root/'source-before.json').read_text()),'source_mechanism':'layers.rs admits rows==1 or verify_rows(rows); functions.rs gdn_norm_gating increments selected_norm_gating for admitted handle selection; explicit on admits rows2..8','runtime_conclusion':'Only this environment selector changed; resolved fused norm-gating selection count increased 192 to 480 while other stream reports remained identical. Evidence supports verify fusion selection, not an independently traced GPU launch count. Report scope text still says M=1 only and has no separate verify-specific counter.','result':'Strict recovery state equality still FAIL. Default inconsistency remains unfixed and is not established as the root cause.'}
(root/'selector-evidence.json').write_text(json.dumps(selector,indent=2)+'\n')
print(json.dumps({key:value for key,value in result.items() if key not in ['cases','stream_forward_changes']},indent=2))
for case in comparisons:
    print('accepted',case['accepted'],'changed_fields',case['changed_fields'])
    for label,arrays in case['region_arrays'].items():
        print(label,'eager',len(arrays['eager']),'fused',len(arrays['fused']),'same',arrays['exact_array_equal'])
manifest = {str(path.relative_to(root)):digest(path) for path in root.rglob('*') if path.is_file() and path.name not in ['manifest.json','manifest.sha256']}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(root/'manifest.sha256').write_text(digest(root/'manifest.json')+'  manifest.json\n')
