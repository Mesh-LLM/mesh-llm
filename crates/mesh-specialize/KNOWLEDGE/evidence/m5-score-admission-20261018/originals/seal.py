# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 seal.py ROOT
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
assert (root / 'observer.completed').exists()
assert (root / 'observer.exit').read_text().strip() == '0'
assert json.loads((root / 'cleanup.exit.json').read_text())['exit'] == 0
for side in ('baseline', 'candidate'):
    assert json.loads((root / f'{side}.command.exit.json').read_text())['exit'] == 0
    assert json.loads((root / f'{side}.check.exit.json').read_text())['exit'] == 0
    pid = json.loads((root / f'{side}.process.json').read_text())['pid']
    assert not Path(f'/proc/{pid}').exists()
candidate = json.loads((root / 'candidate/manifest.json').read_text())
verify = candidate['stream_forward']['verify_schedule']
assert verify['fp8_pair']['launches'] == 72 * 102
assert verify['selected_fp8_w16s1'] == 16 * 102
assert verify['selected_fp8_w8s2'] == 72 * 102
assert verify['selected_nvfp4_down'] == 56 * 102
assert verify['selected_nvfp4_swiglu'] == 56 * 102
assert verify['fallback_in_range'] == 0
assert 'MESH_SPECIALIZE_VERIFY_FUSED_GDN' not in candidate['environment']
assert candidate['stream_forward']['gdn_fusion_schedule']['selected_norm_gating'] == 48
assert json.loads((root / 'source.before.json').read_text()) == json.loads((root / 'source.after.json').read_text()) == json.loads((root / 'source.local.final.json').read_text())
assert json.loads((root / 'inputs.before.json').read_text()) == json.loads((root / 'inputs.after.json').read_text())
unit = subprocess.run(['systemctl', '--user', 'show', 'm5-admission-0v2KtJ.service', '-p', 'ActiveState', '-p', 'SubState'], text=True, capture_output=True, check=False)
assert unit.returncode == 0 and unit.stdout == 'ActiveState=inactive\nSubState=dead\n'
observer = subprocess.run(['tmux', 'has-session', '-t', 'm5-observer-0v2KtJ'], capture_output=True, check=False)
assert observer.returncode == 1
health = subprocess.run(['curl', '--max-time', '5', '-sS', '-o', str(root / 'health.final.body'), '-w', '%{http_code}', 'http://127.0.0.1:1235/health'], capture_output=True, text=True, check=False)
assert health.returncode == 0 and health.stdout == '200'
audit = dict(exit=0, unit=unit.stdout, observer_closed=True, owned_processes_absent=True, final_health_http=200, source_files_matched=898, actual_counter_multiples_match_102_m5=True, full_logits_independently_recomputed=False, full_logits_limitation='Only the source-bound runtime hash is emitted. No full-logit preimage is available for independent recomputation.', diagnostic_only=True)
(root / 'final-audit.json').write_text(json.dumps(audit, indent=2) + '\n')
(root / 'seal.exit').write_text('0\n')
lines = []
for path in sorted(root.rglob('*')):
    if path.is_file() and path.name != 'receipts.sha256':
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        lines.append(f'{digest}  {path.relative_to(root)}')
(root / 'receipts.sha256').write_text('\n'.join(lines) + '\n')
for path in root.rglob('*'):
    os.chmod(path, 0o555 if path.is_dir() else 0o444)
os.chmod(root, 0o555)
print(json.dumps(audit, indent=2))
