# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B suffix-seal.py ROOT. CPU-only final adjudication and seal.
from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path(sys.argv[1])

def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def save(name: str, value) -> None:
    (root/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

differences = json.loads((root/'exact-prior-differences.json').read_text())
paths = [item['path'] for item in differences]
assert paths == ['/model_source/startup_verification_seconds','/request/ptx_path'], paths
invocation = json.loads((root/'depth1-off.invocation.json').read_text())
assert differences[1]['current'] == invocation['argv'][10]
assert differences[0]['prior'] >= 0 and differences[0]['current'] >= 0
observed = json.loads((root/'independent-observation.json').read_text())
assert observed['errors'] == ['entire prior strict/layer00/normalization/recurrence/same-operand report unchanged']
assert observed['prefix_status'] == observed['G_closure']['status'] == observed['W_closure']['status'] == 'PASS'
assert all(value['equal'] for value in observed['comparisons'].values())
assert all(value['nonfinite'] == 0 for value in observed['raw_arrays'].values())
strict = json.loads((root/'full-strict-comparisons.json').read_text())
assert strict['full_cases_equal']
before = json.loads((root/'preservation-before.json').read_text())
after = {path:digest(Path(path)) for path in before}
save('final-preservation.json',{'passed':before == after,'files':len(before),'hashes':after})
assert before == after
assert json.loads((root/'local-full-after.json').read_text()) == json.loads((root/'local-full-before.json').read_text())
assert (root/'observer-exited').exists() and (root/'observer-exit.txt').read_text().strip() == '0'
assert subprocess.run(['tmux','has-session','-t','suffix-observation-MwlMc8'],capture_output=True).returncode != 0
unit = subprocess.run(['systemctl','--user','show','suffix-observation-MwlMc8.service','-p','MainPID','-p','ActiveState','-p','ExecMainStatus'],capture_output=True,text=True,check=True).stdout
assert 'MainPID=0' in unit and 'ActiveState=inactive' in unit and 'ExecMainStatus=0' in unit
states = subprocess.run(['systemctl','--user','show','ninfer-qwen38.service','battlecity-comfy.service','-p','Id','-p','LoadState','-p','ActiveState','-p','MainPID'],capture_output=True,text=True,check=True).stdout
(root/'services-final.txt').write_text(states)
assert 'Id=ninfer-qwen38.service\nLoadState=loaded\nActiveState=active' in states and 'Id=battlecity-comfy.service\nLoadState=loaded\nActiveState=inactive\nMainPID=0' in states
health = subprocess.run(['curl','-sS','--max-time','5','-o',str(root/'health-final.body'),'-w','%{http_code}','http://127.0.0.1:1235/health'],capture_output=True,text=True)
save('health-final.json',{'rc':health.returncode,'http_status':health.stdout,'stderr':health.stderr})
assert health.returncode == 0 and health.stdout == '200'
raw = root/'depth1-off.json'
save('final-adjudication.json',{'status':'PASS','observation_exit':0,'initial_checker_exit':2,'initial_checker_status':'INVALID','initial_checker_reason':'overbroad full report comparison included allowed artifact path and nondeterministic startup duration metadata','exact_differences':differences,'strict_cases_and_all_prior_diagnostic_fields_unchanged':True,'prefix_status':'PASS','stage':observed['stage'],'G_closure':observed['G_closure'],'W_closure':observed['W_closure'],'raw_report':{'path':str(raw),'sha256':digest(raw),'bytes':raw.stat().st_size},'decoded_arrays':len(observed['raw_arrays']),'comparisons':len(observed['comparisons']),'workload_exit':json.loads((root/'workload-exit.json').read_text()),'strict_checker_exit':json.loads((root/'strict-check-exit.json').read_text()),'cleanup_exit':0,'preservation_exit':0,'gpu_invocations':1,'native_mtp_admitted':False,'timing_claim':False,'performance_claim':False,'quality_claim':False,'sanitizer_claim':False,'earliest_arithmetic_cause_claim':False})
files = sorted(path for path in root.rglob('*') if path.is_file() and path.name != 'receipt.sha256')
(root/'receipt.sha256').write_text(''.join(f'{digest(path)}  {path.relative_to(root)}\n' for path in files))
for path in files+[root/'receipt.sha256']:
    path.chmod(0o400)
root.chmod(0o500)
print((root/'final-adjudication.json').read_text())
print('receipt.sha256',digest(root/'receipt.sha256'))
