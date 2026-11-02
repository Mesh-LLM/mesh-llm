#!/usr/bin/env bash
# Carrack CPU-only manifest binding and collection preparation; never launches inference.
# DRIVER_INTEGER=13040 bash fresh-parity-bind.sh ABS_NEW_STAGE ABS_NEW_EVIDENCE ABS_NEW_JOB_TMP
# Local structured fixtures: bash fresh-parity-bind.sh --check-fixtures
# Fixture scratch is retained, never removed. Real preparation never reuses output paths.
set -euo pipefail
fail() { printf 'fresh parity binding: %s\n' "$*" >&2; exit 2; }
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
export BUNDLE=$RT/attention-bundle-d712954489 TREE=$RT/attention-source-d712954489
export ADAPTER_DIR=$RT/final-ninfer-adapter
export NINFER_SOURCE_ROOT=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
export NINFER_ENGINE_LIB=$NINFER_SOURCE_ROOT/build/rtx5090-dev/src/runtime/libninfer_engine.a
export NINFER_LIB=$NINFER_SOURCE_ROOT/build/rtx5090-dev/lib:/opt/cuda/targets/x86_64-linux/lib
export ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
BASE=$TREE/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/parity-manifest-default-quality.json
export PLAN=$RT/inputs/final-parity-plan.sh
PREFLIGHT=$RT/inputs/fresh-parity-preflight.sh
export RUN_PARITY=$TREE/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-parity.sh
REV=d7129544895bf001b2882e4f929a379fc3e58433
PIN=2c94555b8a74c3feff25df8a50b767c22961e559
GPU_UUID=GPU-80ded6bd-1a89-2628-3d94-902187dbab1d
# Shared binding operation and structured fixtures use the same Python implementation.
bind_manifest() {
    python3 - "$@" <<'PY'
import hashlib, io, json, os, pathlib, struct, sys, tarfile, tempfile

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def tokenizer_digest(path):
    # native_source.rs::hash_tokenizer -> NinferArtifact::copy_object:
    # hash exact encoded resource bytes at aligned payload + object.offset.
    with open(path, 'rb') as f:
        header = f.read(32)
        assert len(header) == 32 and header[:8] == b'NINFER\0\x03', 'not NInfer v3'
        size = struct.unpack('<Q', header[8:16])[0]
        assert 0 < size <= 4 * 1024 * 1024, 'invalid directory size'
        raw = f.read(size)
        assert len(raw) == size, 'truncated directory'
        directory = json.loads(raw)
        resource = directory['components']['text']['resources']['tokenizer.json']
        matches = [o for o in directory['objects'] if o['id'] == resource and o['kind'] == 'resource']
        assert len(matches) == 1, 'tokenizer resource missing or ambiguous'
        obj = matches[0]
        payload = (32 + size + 4095) // 4096 * 4096
        offset, count = obj['offset'], obj['bytes']
        assert isinstance(offset, int) and isinstance(count, int) and offset >= 0 and count > 0
        assert payload + offset + count <= os.fstat(f.fileno()).st_size, 'tokenizer outside artifact'
        f.seek(payload + offset)
        h = hashlib.sha256()
        while count:
            block = f.read(min(count, 65536))
            assert block, 'truncated tokenizer'
            h.update(block)
            count -= len(block)
        return h.hexdigest()

def verify_archive(archive, tree):
    # Compare every archived source byte without extraction or modifying TREE.
    with tarfile.open(archive, 'r:') as source:
        seen = set()
        for member in source:
            name = pathlib.PurePosixPath(member.name)
            assert not name.is_absolute() and '..' not in name.parts, 'unsafe archive path'
            assert member.name not in seen, 'duplicate archive entry'
            seen.add(member.name)
            target = pathlib.Path(tree).joinpath(*name.parts)
            assert target.resolve().is_relative_to(pathlib.Path(tree).resolve()), 'source escapes TREE'
            if member.isfile():
                assert target.is_file() and not target.is_symlink(), f'missing source {name}'
                h = hashlib.sha256()
                with source.extractfile(member) as f:
                    for block in iter(lambda: f.read(65536), b''):
                        h.update(block)
                assert digest(target) == h.hexdigest(), f'archive/source mismatch: {name}'
            elif member.isdir():
                assert target.is_dir(), f'missing source directory {name}'
            elif member.issym():
                assert target.is_symlink() and os.readlink(target) == member.linkname, f'symlink mismatch: {name}'
            else:
                raise AssertionError(f'unsupported archive entry: {name}')
        assert seen, 'empty source archive'

def rebind(base, ours, ninfer, model, tokenizer, gpu, driver):
    result = json.loads(json.dumps(base))
    assert result['claim'] == 'final-engine-parity' and result['speculative_identity'] == 'quality'
    for side, identity in [('ours', ours), ('ninfer', ninfer)]:
        result['builds'][side].update(identity)
        result['builds'][side].update(model_sha256=model, tokenizer_sha256=tokenizer, gpu_uuid=gpu, driver=driver)
    fastest = [c for c in result['cells'] if c['key']['profile'] == 'fastest']
    assert len(fastest) == 5 and all(c['resolved']['kv'] == 'fp8' and
        c['resolved']['mtp_depth'] == 4 and c['resolved']['head'] == 'optimized' for c in fastest), 'unexpected fastest config'
    return result

if sys.argv[1] == '--check-fixtures':
    base_path = sys.argv[2]
    root = pathlib.Path(tempfile.mkdtemp(prefix='fresh-parity-bind-fixtures-'))
    base = json.load(open(base_path))
    raw_tokenizer = b'{"fixture":"embedded tokenizer bytes"}\n'
    directory = {'components': {'text': {'resources': {'tokenizer.json': 'tok'}}},
                 'objects': [{'id': 'tok', 'kind': 'resource', 'offset': 7, 'bytes': len(raw_tokenizer)}]}
    raw = json.dumps(directory).encode()
    payload = (32 + len(raw) + 4095) // 4096 * 4096
    artifact = root / 'fixture.ninfer'
    with open(artifact, 'xb') as f:
        f.write(b'NINFER\0\x03' + struct.pack('<Q', len(raw)) + bytes(16) + raw)
        f.write(bytes(payload - f.tell()) + b'padding' + raw_tokenizer + b'excluded suffix')
    token = tokenizer_digest(artifact)
    assert token == hashlib.sha256(raw_tokenizer).hexdigest()
    print('PASS tokenizer hashes only actual embedded resource bytes')
    identity = {k: hashlib.sha256(k.encode()).hexdigest() for k in
                ['source_tree_sha256', 'build_receipt_sha256', 'executable_sha256', 'ptx_sha256']}
    identity['source_revision'] = 'fixture-revision'
    bound = rebind(base, identity, identity, digest(artifact), token, 'fixture-gpu', 'fixture-driver')
    assert {k:v for k,v in bound.items() if k != 'builds'} == {k:v for k,v in base.items() if k != 'builds'}
    for side in ['ours', 'ninfer']:
        assert all(bound['builds'][side][k] == v for k,v in identity.items())
        assert bound['builds'][side]['model_sha256'] == digest(artifact)
        assert bound['builds'][side]['tokenizer_sha256'] == token
        assert bound['builds'][side]['gpu_uuid'] == 'fixture-gpu'
        assert bound['builds'][side]['driver'] == 'fixture-driver'
    print('PASS only build identity fields change; claim/cells/prompts/threshold keys remain exact')
    tree = root / 'tree'
    tree.mkdir()
    (tree / 'source.rs').write_bytes(b'fixture source\n')
    archive = root / 'source.tar'
    with tarfile.open(archive, 'w') as tar:
        tar.add(tree / 'source.rs', arcname='source.rs')
    verify_archive(archive, tree)
    (tree / 'source.rs').write_bytes(b'mutated source\n')
    try:
        verify_archive(archive, tree)
    except AssertionError:
        print('PASS archive linkage accepts exact source and rejects changed source')
    else:
        raise AssertionError('changed archive/source linkage admitted')
    (root / 'bound.json').write_text(json.dumps(bound, indent=2) + '\n')
    print(f'FIXTURES_ONLY artifacts={root}; no real preparation or inference')
else:
    stage, base_path, archive, tree, rev, pin, gpu, driver, ot, nt = sys.argv[1:]
    verify_archive(archive, tree)
    bundle, adapter = pathlib.Path(os.environ['BUNDLE']), pathlib.Path(os.environ['ADAPTER_DIR'])
    exe = digest(bundle / 'xtask')
    ours = dict(source_revision=rev, source_tree_sha256=ot, build_receipt_sha256=digest(bundle / 'SHA256SUMS'),
                executable_sha256=exe, ptx_sha256=digest(bundle / 'probes.ptx'))
    ninfer = dict(source_revision=pin, source_tree_sha256=nt, build_receipt_sha256=digest(adapter / 'SHA256SUMS'),
                  executable_sha256=exe, ptx_sha256=digest(os.environ['NINFER_ENGINE_LIB']))
    artifact = os.environ['ARTIFACT']
    bound = rebind(json.load(open(base_path)), ours, ninfer, digest(artifact), tokenizer_digest(artifact), gpu, driver)
    stage = pathlib.Path(stage)
    with open(stage / 'manifest.json', 'x') as f:
        json.dump(bound, f, indent=1)
        f.write('\n')
    with open(stage / 'quality.json', 'xb') as f:
        f.write(b'[]\n')
    with open(stage / 'binding-pending.json', 'x') as f:
        json.dump(dict(schema='fresh-parity-binding-v1', quality_status='pending',
            fastest=dict(kv='fp8', mtp_depth=4, head='optimized', selection='provisional-unmeasured'),
            speculative_token_identity_certified=False, c2_complete=False,
            archive_sha256=digest(archive), base_manifest_sha256=digest(base_path),
            driver_integer_source='caller-verified CUDA API observation'), f, indent=2)
        f.write('\n')
PY
}
if [[ ${1:-} == --check-fixtures ]]; then
    [[ $# == 1 ]] || fail 'fixture mode takes no additional arguments'
    HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
    bind_manifest --check-fixtures "$HERE/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/parity-manifest-default-quality.json"
    exit 0
fi
[[ $# == 3 ]] || fail 'usage: DRIVER_INTEGER=13040 bash fresh-parity-bind.sh ABS_NEW_STAGE ABS_NEW_EVIDENCE ABS_NEW_JOB_TMP'
[[ ${DRIVER_INTEGER:-} == 13040 ]] || fail 'require caller-verified DRIVER_INTEGER=13040 from current CUDA API observation'
STAGE=$1; ROOT=$2; export JOB_TMP=$3
for path in "$STAGE" "$ROOT" "$JOB_TMP"; do
    [[ $path == /* && ! -e $path && ! -L $path ]] || fail "require absolute unused output: $path"
    [[ $(realpath -m "$path") == "$path" ]] || fail "output must be canonical without symlink ancestors: $path"
    [[ -d $(dirname "$path") ]] || fail "output parent missing: $path"
done
for a in "$STAGE" "$ROOT" "$JOB_TMP"; do
    for b in "$STAGE" "$ROOT" "$JOB_TMP"; do
        [[ $a == "$b" || $a != "$b/"* ]] || fail 'outputs must not overlap'
    done
done
[[ $STAGE != "$ROOT" && $STAGE != "$JOB_TMP" && $ROOT != "$JOB_TMP" ]] || fail 'outputs must be distinct'
[[ $(nvidia-smi --id=0 --query-gpu=uuid,driver_version --format=csv,noheader,nounits) == "$GPU_UUID, 615.78.08" ]] || fail 'GPU0 UUID or NVIDIA driver differs'
for file in "$BASE" "$PREFLIGHT" "$PLAN" "$RUN_PARITY" "$NINFER_ENGINE_LIB" "$ARTIFACT"; do
    [[ -s $file ]] || fail "required input missing: $file"
done
ARCHIVE=$RT/final-tree-d712954489.tar
# Both checksummed receipts are themselves covered by the bundle SHA256SUMS.
(cd "$BUNDLE" && sha256sum -c SHA256SUMS && sha256sum -c build-inputs.sha256)
(cd "$TREE" && sha256sum -c "$BUNDLE/source-inputs.sha256")
# Require the exact source archive in the checked build-input receipt, not a nearby archive.
archive_sha=$(sha256sum "$ARCHIVE" | cut -d' ' -f1)
awk -v hash="$archive_sha" -v file="$ARCHIVE" '
    $1==hash && $2==file {count++} END {exit count!=1}
    ' "$BUNDLE/build-inputs.sha256" || fail 'source archive is not uniquely bound by build-input receipt'
IFS= read -r actual_revision < "$BUNDLE/SOURCE_REVISION"
[[ $actual_revision == "$REV" ]] || fail 'bundle revision differs'
[[ $(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" rev-parse HEAD) == "$PIN" && -z $(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" status --porcelain) ]] || fail 'NInfer revision/cleanliness mismatch'
ours_tree=$(cd "$TREE" && find crates/mesh-specialize/src crates/mesh-specialize/reference tools/xtask/src \
    -type f -name '*.rs' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
ninfer_tree=$(GIT_MASTER=1 git -C "$NINFER_SOURCE_ROOT" archive HEAD | sha256sum | cut -d' ' -f1)
mkdir "$STAGE"
bind_manifest "$STAGE" "$BASE" "$ARCHIVE" "$TREE" "$REV" "$PIN" "$GPU_UUID" "$DRIVER_INTEGER" "$ours_tree" "$ninfer_tree"
(cd "$STAGE" && sha256sum manifest.json quality.json binding-pending.json > INPUTS.sha256)
mkdir "$ROOT"
# JOB_TMP must still be absent here: the reviewed planner creates it exclusively
# for this preparation after preflight checks that it has not been used.
export MANIFEST_SRC=$STAGE/manifest.json QUALITY_SRC=$STAGE/quality.json
PARITY_COLLECTION_ONLY=1 bash "$PREFLIGHT" "$ROOT"
printf 'BINDING_PREPARED stage=%s evidence=%s job_tmp=%s\n' "$STAGE" "$ROOT" "$JOB_TMP"
printf 'Quality pending; fastest FP8/MTP4 provisional, unmeasured; token-ID identity objective outstanding.\n'
printf 'No collection run was launched. Retain all preparation receipts; C2 is not complete.\n'
