#!/usr/bin/env bash
# Read-only CPU audit. Never builds or modifies either evidence/source root.
# bash this.sh ABS_BASE_REPRODUCTION ABS_CANDIDATE EXPECTED_CANDIDATE_FILE_SHA NEW_ABS_JSON
set -Eeuo pipefail
[[ $# == 4 ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1
exec python3 - "$@" <<'PYAUDIT'
import hashlib, json, os, pathlib, re, subprocess, sys, tarfile
def need(ok, message):
    if not ok: raise ValueError(message)
def canonical(value, new=False):
    p = pathlib.Path(value)
    need(p.is_absolute() and str(p) == value and '..' not in p.parts, 'noncanonical absolute path')
    need((p.parent.resolve(strict=True) / p.name if new else p.resolve(strict=True)) == p, 'symlink path alias')
    if new: need(not p.exists() and not p.is_symlink(), 'output exists')
    return p
base, candidate = map(canonical, sys.argv[1:3]); expected = sys.argv[3]; output = canonical(sys.argv[4], True)
need(base != candidate and not base.is_relative_to(candidate) and not candidate.is_relative_to(base), 'overlapping roots')
need(not output.is_relative_to(base) and not output.is_relative_to(candidate), 'output must be outside evidence roots')
need(re.fullmatch('[0-9a-f]{64}', expected), 'candidate digest syntax')
inputs = {}
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()
def bind(p):
    r = dict(path=str(p), resolved=str(p.resolve(strict=True)), sha256=sha(p))
    need(str(p) not in inputs or inputs[str(p)] == r, 'changing input')
    inputs[str(p)] = r; return r['sha256']
def read_json(p):
    def pairs(items):
        d = {}
        for k, v in items: need(k not in d, 'duplicate JSON field'); d[k] = v
        return d
    bind(p); return json.loads(p.read_bytes(), object_pairs_hook=pairs)
def safe(name):
    p = pathlib.PurePosixPath(name)
    return bool(name) and not p.is_absolute() and str(p) == name and '..' not in p.parts and '\\' not in name
def tree(root):
    rows = {}
    def walk(folder):
        for p in sorted(folder.iterdir()):
            name = p.relative_to(root).as_posix(); need(safe(name), 'unsafe source path')
            if p.is_symlink():
                need(p.resolve(strict=True).is_relative_to(root), 'escaping source symlink')
                rows[name] = dict(path=name, symlink=os.readlink(p))
            elif p.is_dir(): walk(p)
            else:
                need(p.is_file(), 'special source file'); rows[name] = dict(path=name, sha256=bind(p), mode=p.stat().st_mode & 0o777)
    walk(root); return rows
def mapping(rows):
    need(type(rows) is list and rows, 'empty source inventory'); result = {}
    for r in rows:
        need(type(r) is dict and safe(r['path']) and r['path'] not in result, 'duplicate/unsafe source row')
        need(set(r) in ({'path','sha256','mode'}, {'path','symlink'}), 'source row schema'); result[r['path']] = r
    return result
producer = 'crates/mesh-specialize/kernels/nvptx/fp8_gemm_tail_producer.rs'
report = dict(schema='packed-device-source-audit-v1', audit_completed=False, historical_candidate_build_authenticated=False,
    limitations=['candidate original build command/environment were not captured; no reconstruction is an original receipt',
    'current tool/source hashes are a new audit, not candidate pre-build hashes or proof of historical compiler use',
    'offline ptxas/SASS receipts are not GPU execution or driver-JIT equivalence; later host-loaded transformations are separate'])
rc = 1
try:
    sums = base / 'SHA256SUMS'; bind(sums)
    for line in sums.read_text().splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line); need(m and safe(m[2]), 'base checksum syntax')
        need(bind(base / m[2]) == m[1], 'base receipt checksum')
    for name in ('build.exit','transform.exit','comparison.exit','postcheck.exit','wrapper.exit'):
        p = base / name; bind(p); need(p.read_text().strip() == '0', 'failed base ' + name)
    m = read_json(base / 'manifest.json')
    need(m['schema'] == 'fresh-authenticated-ptx-rebuild-v1' and m['byte_equal'] is True and m['historical_exit_claim'] is False, 'base manifest')
    need(m['archive_sha256'] == 'd056c6432f7dba427c56d1c9bdb973d6b36176f6f88fa36e4edb7ef0ba8230e0' and
         m['transformed_ptx_sha256'] == m['expected_ptx_sha256'] == '11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a', 'base identity')
    external = read_json(base / 'external-inputs.before.json'); archives = []
    for r in external:
        p = pathlib.Path(r['path']); need(p.is_absolute() and str(p.resolve(strict=True)) == r['resolved'] and bind(p) == r['sha256'], 'base external input changed')
        if r['sha256'] == m['archive_sha256']: archives.append(p)
    need(len(archives) == 1, 'ambiguous original archive')
    original = mapping(read_json(base / 'source-files.before.json'))
    need(mapping(read_json(base / 'source-files.after.json')) == original and tree(base / 'src') == original, 'base source changed')
    archived = {}
    with tarfile.open(archives[0], 'r:') as tar:
        for member in tar:
            if member.isdir(): continue
            need(safe(member.name) and member.name not in archived, 'unsafe archive')
            if member.issym(): archived[member.name] = dict(path=member.name, symlink=member.linkname)
            else:
                need(member.isfile(), 'unsupported archive member')
                with tar.extractfile(member) as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
                archived[member.name] = dict(path=member.name, mode=member.mode & 0o777, sha256=digest)
    need(archived == original, 'original archive/source inventory differs')
    need(bind(base / 'original-attention-sliced-build.sh') == m['original_script_sha256'] == 'a11681649ee9815e4c9756e519bbeb980eec72e2773d4ea0c01f4cec7a1215aa', 'original script')
    changed = tree(candidate / 'src'); need(set(changed) == set(original), 'candidate source membership')
    delta = [n for n in original if changed[n] != original[n]]
    need(delta == [producer] and changed[producer]['sha256'] == expected and changed[producer]['mode'] == original[producer]['mode'], 'not exactly approved producer byte delta')
    for name in ('build.exit', 'ptxas.exit'):
        p = candidate / name; bind(p); need(p.read_text().strip() == '0', 'failed candidate ' + name)
    for name in ('build.log','ptxas.log','probes.ptx','probes.sass'): need((candidate / name).is_file(), 'missing candidate artifact'); bind(candidate / name)
    # The retained compiler output is at the actual candidate target path.
    raw = candidate / 'target/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx'; bind(raw)
    transform = (base / 'transform.pl'); bind(transform)
    recorded = read_json(base / 'transform.argv.json')
    need(recorded == ['perl','-0pi','-e',transform.read_text(),str(base / 'probes.ptx')], 'base transformation argv')
    perl = pathlib.Path('/usr/bin/perl'); bind(perl)
    # -0p on stdin runs the exact authenticated Perl program without editing PTX.
    p = subprocess.run([str(perl), '-0p', '-e', transform.read_text()], input=raw.read_bytes(), capture_output=True,
        env={'PATH':'/usr/bin:/bin','LC_ALL':'C'}, timeout=60)
    need(p.returncode == 0 and p.stdout == (candidate / 'probes.ptx').read_bytes(), 'raw-to-transformed PTX mismatch')
    need(tree(base / 'src') == original and tree(candidate / 'src') == changed, 'source changed during audit')
    report.update(audit_completed=True, source_delta=delta, candidate_file_sha256=expected,
        archive_sha256=m['archive_sha256'], raw_ptx_sha256=sha(raw), transformed_ptx_sha256=sha(candidate / 'probes.ptx'),
        sass_sha256=sha(candidate / 'probes.sass'), transformation_exit_code=p.returncode,
        base_gaps=m['gaps'], status='SOURCE_AND_RETAINED_ARTIFACTS_VERIFIED_WITH_HISTORICAL_GAPS'); rc = 0
except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, tarfile.TarError) as e:
    report['error'] = str(e)
for r in inputs.values():
    p = pathlib.Path(r['path'])
    if str(p.resolve(strict=True)) != r['resolved'] or sha(p) != r['sha256']: report['error'] = 'input changed during audit'; rc = 1; report['audit_completed'] = False
report['read_inputs'] = list(inputs.values()); report['audit_exit_code'] = rc
with output.open('x') as f: json.dump(report, f, indent=2); f.write('\n')
sys.exit(rc)
PYAUDIT
