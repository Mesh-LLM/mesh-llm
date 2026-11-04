#!/usr/bin/env bash
# Explicit retained-native admission. Never a fallback or a family launcher.
declare -A FRESH_REQUESTS=() FRESH_REQUEST_HASHES=()

fresh_racecheck_environment() {
    local name suffix
    for name in ${!FRESH_RACECHECK_@}; do
        case $name in
            FRESH_RACECHECK_REQUEST_SHA256_*) suffix=${name#FRESH_RACECHECK_REQUEST_SHA256_};;
            FRESH_RACECHECK_REQUEST_*) suffix=${name#FRESH_RACECHECK_REQUEST_};;
            *) printf 'unknown fresh racecheck variable: %s\n' "$name" >&2; exit 2;;
        esac
        [[ $suffix == BF16_OFF || $suffix == BF16_AUTO || $suffix == FP8_OFF || $suffix == FP8_AUTO ]] || exit 2
        [[ ${ORDINARY_VERIFY_POLICY_EXPECTATION:-} == ordinary-exact-default-v1 ]] || {
            printf 'fresh requests require explicit ordinary-default expectation\n' >&2; exit 2;
        }
    done
}

fresh_racecheck_required() {
    local suffix="${1^^}_${2^^}" name path hash key
    name="FRESH_RACECHECK_REQUEST_$suffix"; path=${!name:-}
    name="FRESH_RACECHECK_REQUEST_SHA256_$suffix"; hash=${!name:-}
    [[ $path == /* && -s $path && ! -L $path && $hash =~ ^[0-9a-f]{64}$ ]] || {
        export PRECHECK_ERROR="missing absolute fresh request/external SHA256: $suffix"; exit 2;
    }
    for key in RACECHECK_REUSE RACECHECK_FAMILIES RACECHECK_CONFIG RACECHECK_MANIFEST RACECHECK_RECEIPTS \
        "RACECHECK_REUSE_$suffix" "RACECHECK_FAMILIES_$suffix" "RACECHECK_CONFIG_$suffix" \
        "RACECHECK_MANIFEST_$suffix" "RACECHECK_RECEIPTS_$suffix"; do
        [[ -z ${!key:-} ]] || { export PRECHECK_ERROR="fresh/legacy racecheck input conflict: $key"; exit 2; }
    done
}

fresh_racecheck_check() {
    python3 - "${here:?runner directory required}" "$1" "$2" "$3" "$4" "$5" "$X" "$P" "$ARTIFACT" \
        "$ROOT/inputs/wiki-32k.txt" "$SANITIZER" "${RACECHECK_PROFILER:-}" \
        "${RACECHECK_DISASSEMBLER:-}" "${RACECHECK_REPLAY:-}" \
        "$OUT/candidate-selectors.json" "$OUT/ordinary-verify-policy-expectation.json" <<'PYFRESH'
import importlib.util
from pathlib import Path
import sys
here, request, expected, kv, graph, live_gpu, x, ptx, model, prompt, san, prof, disasm, replay, selectors, policy = sys.argv[1:]
spec = importlib.util.spec_from_file_location('runner_fresh_admission', Path(here) / 'racecheck-validation/fresh_admission.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
try:
    t = a.Inputs(); path = a.absolute(request)
    a.c.require(t.ref(path)['sha256'] == expected, 'external request digest mismatch')
    r = t.load(path); a.c.obj(r, a.REQUEST_FIELDS, 'runner request')
    a.c.require(r['schema'] == 'fresh-default-racecheck-admission-request-v1', 'request schema')
    cur = a.c.obj(r['current'], ('inputs','tools','gpu_identity','kv','graph','case','selectors','ordinary_verify_policy_expectation'), 'current')
    a.c.obj(cur['inputs'], ('xtask','ptx','model','prompt'), 'current inputs')
    a.c.obj(cur['tools'], ('sanitizer','profiler','disassembler','replay'), 'current tools')
    a.c.require(cur['selectors'] == t.load(Path(selectors)) == {} and cur['ordinary_verify_policy_expectation'] == a.POLICY,
                'runner selector/policy mismatch')
    a.c.require(t.load(Path(policy)) == dict(schema='ordinary-verify-policy-expectation-v1', expectation=a.POLICY), 'frozen runner policy')
    expected_case = dict(prompt_tokens=2049,chunk_rows=2048,capacity=40960,output_tokens=16,path='fresh',depth=4,
                         graph=graph,kv=kv,stop_tokens=[],failure='none')
    a.c.require(cur['kv'] == kv and cur['graph'] == graph and cur['case'] == expected_case, 'runner partition/case mismatch')
    for key, value in dict(xtask=x,ptx=ptx,model=model,prompt=prompt).items():
        a.c.require(cur['inputs'][key] == t.ref(a.absolute(value)), 'runner current input mismatch: '+key)
    for key, value in dict(sanitizer=san,profiler=prof,disassembler=disasm,replay=replay).items():
        a.c.require(cur['tools'][key] == t.ref(a.absolute(value)), 'runner tool mismatch: '+key)
    for key in ('input_digest_manifest','config','manifest','families','review','product_identity','product_source_archive','product_build_receipt'):
        t.artifact(r[key])
    config = t.load(Path(r['config']['path'])); a.c.config(config, Path(r['config']['path']).parent)
    a.c.require(config['ordinary_verify_policy_expectation'] == a.POLICY and config['selectors'] == {} and
                config['environment']['canonical_target'] == 'off', 'config policy mismatch')
    a.c.require(all(config[k] == cur[k] for k in ('inputs','case','kv','graph','selectors')), 'config current mismatch')
    a.c.require(all(config['tools'][k]['binary'] == cur['tools'][k] for k in cur['tools']), 'config tool mismatch')
    gpu_path = t.artifact(cur['gpu_identity']); gpu = a.gpu_identity(gpu_path)
    a.c.require(config['gpu'] == gpu, 'request/config GPU mismatch')
    if live_gpu:
        t.ref(Path(live_gpu)); a.c.require(a.gpu_identity(Path(live_gpu)) == gpu, 'live runner GPU mismatch')
    collection_root = a.absolute(r['collection'])
    collection = a.fi.inventory(collection_root, Path(r['input_digest_manifest']['path']))
    a.c.require(collection['case'] == expected_case, 'raw collection partition mismatch')
    for row in collection['read_inputs']: t.artifact(row)
    roles = collection['collector_input_roles']
    for key in ('xtask','ptx','model','prompt'): a.c.require(roles[key] == cur['inputs'][key], 'raw product differs')
    for key in ('sanitizer','replay'): a.c.require(roles[key] == cur['tools'][key], 'raw tool differs')
    for phase in ('before','after'):
        comfy = collection_root / ('comfy-'+phase+'.txt'); t.ref(comfy)
        a.c.require(comfy.read_bytes() == b'false\n', 'Comfy must be false')
    for key in ('manifest','families','review'):
        doc = t.load(Path(r[key]['path'])); t.nested(doc, Path(r[key]['path']).parent)
    manifest = t.load(Path(r['manifest']['path'])); families = t.load(Path(r['families']['path']))
    a.c.obj(manifest, ('schema','config','trace','sass','trace_inventory','sass_inventory','symbols','obligation_rule'), 'manifest')
    a.c.obj(families, ('schema','config','families'), 'families')
    a.c.require(manifest['schema'] == 'racecheck-coverage-v2' and manifest['obligation_rule'] == a.RULE and
                families['schema'] == 'racecheck-families-v1' and manifest['config'] == families['config'] == config, 'sidecar config/rule')
    a.c.require(type(manifest['symbols']) is list and manifest['symbols'] and
                all(s['mode'] == 'full' and s['witnesses'] == [] for s in manifest['symbols']), 'full obligation required')
    review = t.load(Path(r['review']['path']))
    a.c.obj(review, ('schema','decision','reviewer','bindings','derivers','evidence','limitations'), 'review')
    a.c.require(review['schema'] == 'fresh-default-racecheck-review-v1' and review['decision'] == 'approve-all-launched-full-v1', 'review decision')
    expected_bindings = {k:r[k] for k in ('input_digest_manifest','config','manifest','families','product_identity','product_source_archive','product_build_receipt')}
    expected_bindings['collection_checksums'] = t.ref(collection_root/'SHA256SUMS')
    a.c.require(review['bindings'] == expected_bindings, 'review request bindings')
    a.c.text(review['reviewer'],'reviewer'); a.c.unique_strings(review['limitations'],'review limitations')
    required = {'admission','checker','reuse','family_inventory','collector_script','collector_support','supervisor','runner','product_builder'}
    a.c.require(type(review['derivers']) is dict and set(review['derivers']) >= required, 'derivation tools')
    a.c.obj(review['evidence'],('trace_global_ordinal_alignment','driver_image_binding','sanitizer_support'),'review evidence')
    for row in (*review['evidence'].values(), *review['derivers'].values()): t.artifact(row, nonempty=True)
    for name, file in dict(admission='fresh_admission.py',checker='check.py',reuse='reuse.py',family_inventory='fresh_family_inventory.py').items():
        a.c.require(review['derivers'][name] == t.ref(Path(here)/'racecheck-validation'/file), 'validator source mismatch')
    identity = t.load(t.artifact(r['product_identity']))
    if type(identity) is dict and identity.get('schema') == 'coherent-separate-product-v1':
        a.c.require(review['derivers'].get('coherent_product') == t.ref(Path(a.coherent.__file__).resolve()),
                    'reviewed coherent product code mismatch')
    # Use the product validator only after binding its reviewed code. This is
    # pure preflight; actual admission executes both native CPU replays later.
    a.product_binding(r, cur, t)
    for name, role in dict(collector_script='script',collector_support='collector',supervisor='supervisor',runner='runner').items():
        a.c.require(review['derivers'][name] == roles[role], 'collection source mismatch')
    t.ref(Path(here)/'fresh_racecheck.sh'); t.recheck()
    for row in sorted(t.refs.values(),key=lambda x:x['path']): print(row['sha256']+'  '+row['path'])
except (a.c.Invalid,OSError,ValueError,TypeError,KeyError,AttributeError,a.ET.ParseError) as exc:
    print('fresh request preflight rejected: '+str(exc),file=sys.stderr); sys.exit(2)
PYFRESH
}

fresh_racecheck_freeze() {
    [[ -n ${ORDINARY_POLICY_EXPECTATION:-} ]] || return 0
    local kv graph suffix name request expected copy
    for kv in bf16 fp8; do for graph in off auto; do
        selected "stack-sanitizer/$kv/$graph/racecheck" || continue
        fresh_racecheck_required "$kv" "$graph"
        suffix="${kv^^}_${graph^^}"; name="FRESH_RACECHECK_REQUEST_$suffix"; request=${!name}
        name="FRESH_RACECHECK_REQUEST_SHA256_$suffix"; expected=${!name}
        copy="$OUT/fresh-racecheck-$kv-$graph-request.json"
        fresh_racecheck_check "$request" "$expected" "$kv" "$graph" "" > "$OUT/fresh-$kv-$graph-inputs.sha256" || {
            export PRECHECK_ERROR="fresh request preflight failed: $suffix"; exit 2;
        }
        cp -- "$request" "$copy"
        [[ $(sha256sum "$copy") == "$expected  $copy" ]] || exit 2
        FRESH_REQUESTS[${kv}_${graph}]=$copy; FRESH_REQUEST_HASHES[${kv}_${graph}]=$expected
        cat "$OUT/fresh-$kv-$graph-inputs.sha256" >> "$OUT/inputs.sha256"
        sha256sum "$copy" "$OUT/fresh-$kv-$graph-inputs.sha256" >> "$OUT/inputs.sha256"
    done; done
    readonly FRESH_REQUESTS FRESH_REQUEST_HASHES
}

fresh_racecheck_dispatch() {
    local kv=$1 graph=$2 id="stack-sanitizer/$1/$2/racecheck" key="${1}_${2}"
    local base="$OUT/${id//\//__}" request=${FRESH_REQUESTS[$key]:-} expected=${FRESH_REQUEST_HASHES[$key]:-}
    local rc=2 ok=false report="$base/admission.json" gpu="$base/current-gpu.xml" digest command="" command_hash="" gpu_hash="" admission_rc=null
    mkdir "$base"
    if [[ -n $request ]]; then
        run_command "$id/current-identity" nvidia-smi -i 0 -q -x
        rc=$COMMAND_RC
        if [[ $rc == 0 ]]; then
            cp "$OUT/${id//\//__}__current-identity.log" "$gpu"
            gpu_hash=$(sha256sum "$gpu"); gpu_hash=${gpu_hash%% *}
            rc=2
            if fresh_racecheck_check "$request" "$expected" "$kv" "$graph" "$gpu" > "$base/current-inputs.sha256"; then
                run_command "$id/admission" python3 "$here/racecheck-validation/fresh_admission.py" "$request" "$report"
                rc=$COMMAND_RC; admission_rc=$COMMAND_RC; command="$OUT/${id//\//__}__admission.command"
                command_hash=$(sha256sum "$command"); command_hash=${command_hash%% *}
                if [[ $rc == 0 ]] && jq -e '.validation_exit_code==0 and .evidence_origin=="precollected-native" and
                    .execution_in_this_run==false and .replay_executed_in_this_validation==true and
                    .coverage.passed==true and .coverage.obligation_rule=="all-launched-full-v1" and
                    .coverage.obligation_coverage=="full-launches" and .coverage.isa_proof==false and
                    (.original_statuses|type)=="object" and (.original_statuses|length)>0' "$report" >/dev/null; then
                    if fresh_racecheck_check "$request" "$expected" "$kv" "$graph" "$gpu" > "$base/after-inputs.sha256" &&
                        cmp -s "$base/current-inputs.sha256" "$base/after-inputs.sha256"; then ok=true; else rc=2; fi
                elif [[ $rc == 0 ]]; then rc=2; fi
            fi
        fi
    fi
    if [[ ! -f $report ]]; then
        jq -n --argjson rc "$rc" '{validation_exit_code:$rc,evidence_origin:"precollected-native",execution_in_this_run:false,error:"fresh admission did not complete"}' > "$report"
    fi
    digest=$(sha256sum "$report"); digest=${digest%% *}
    jq -nc --arg id "$id" --argjson rc "$rc" --argjson admission_rc "$admission_rc" --argjson ok "$ok" --arg report "$report" --arg hash "$digest" \
        --arg request "$request" --arg expected "$expected" --arg command "$command" --arg command_hash "$command_hash" \
        --arg gpu "$gpu" --arg gpu_hash "$gpu_hash" --slurpfile proof "$report" \
        '{id:$id,exit_code:$rc,admission_exit_code:$admission_rc,passed:$ok,report:$report,report_sha256:$hash,
          evidence_origin:"precollected-native",execution_in_this_run:false,
          request:$request,request_sha256:$expected,admission_command:$command,admission_command_sha256:$command_hash,
          current_gpu_identity:{path:$gpu,sha256:$gpu_hash},original_statuses:($proof[0].original_statuses//{}),
          collector_status:($proof[0].collector_status//null)}' >> "$OUT/rows.jsonl"
}
