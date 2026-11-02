#!/usr/bin/env bash
# Local process/environment fixtures only; never launch CUDA or probe services.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/run-qualification.sh"
base=${SELECTOR_TEST_EVIDENCE_ROOT:-${TMPDIR:-/tmp}}
mkdir -p "$base"
suite=$(mktemp -d "$base/qualification-selectors.XXXXXX")
selector=MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED
exact_keys=(MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT
    MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION)
exact_json='{"MESH_SPECIALIZE_GDN_CANONICAL_INPUT":"on","MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT":"on","MESH_SPECIALIZE_GDN_VERIFY_MLP":"on","MESH_SPECIALIZE_GDN_VERIFY_ATTENTION":"on"}'

# Exercise the actual timeout/command logger with ordinary env processes.
for choice in absent empty on off; do
    (
        OUT="$suite/$choice"; mkdir "$OUT"
        case $choice in
            absent) unset CANDIDATE_SELECTORS;;
            empty) CANDIDATE_SELECTORS="$OUT/source.json"; printf '{}\n' > "$CANDIDATE_SELECTORS";;
            *) CANDIDATE_SELECTORS="$OUT/source.json"; jq -n --arg v "$choice" --arg k "$selector" '{($k):$v}' > "$CANDIDATE_SELECTORS";;
        esac
        freeze_candidate_selectors
        export MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=external MESH_SPECIALIZE_UNREVIEWED=on
        clear_specialize_environment
        [[ ${MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED+set} != set && ${MESH_SPECIALIZE_UNREVIEWED+set} != set ]]
        if [[ $choice == on || $choice == off ]]; then
            digest=$(sha256sum "$OUT/source.json"); digest=${digest%% *}
            jq -e --arg d "$digest" --arg k "$selector" --arg v "$choice" \
                '.input_sha256==$d and .selectors=={($k):$v}' "$OUT/candidate-selector-provenance.json" >/dev/null
            # Editing the original input cannot change the frozen process selection.
            printf '{}\n' > "$OUT/source.json"
            if (CANDIDATE_ENV=("$selector=external")) 2>/dev/null; then exit 1; fi
        else
            jq -e '.selectors=={}' "$OUT/candidate-selector-provenance.json" >/dev/null
        fi
        for id in operator/check sanitizer/memcheck/check interleaving/bf16/off \
            boundary/bf16/off eos/bf16/off/midround failure/bf16/off/forward \
            stack-sanitizer/bf16/off/memcheck stack-sanitizer/fp8/auto/racecheck/family/coverage \
            quality/bf16/512/on quality/bf16/512/repeat quality/fp8/512/on-decode \
            quality/fp8/512/repeat-decode generation/bf16/story-128/on \
            quality/bf16/512/off quality/bf16/512/compare quality/bf16/512/compare-decode \
            generation/fp8/story-128/off; do
            run_command "$id" env
            [[ $COMMAND_RC == 0 ]]
            log="$OUT/${id//\//__}.log"
            if candidate_launch "$id" && [[ $choice == on || $choice == off ]]; then
                grep -Fxq "$selector=$choice" "$log"
            elif grep -q '^MESH_SPECIALIZE_' "$log"; then exit 1; fi
        done
        # A named candidate must never consume legacy bundle-only reuse receipts.
        if [[ $choice == on || $choice == off ]]; then
            mkdir -p "$OUT/reuse/out-family"
            touch "$OUT/reuse/family.done" "$OUT/reuse/out-family/case-0000.json"
            printf 'kernel 1\n' > "$OUT/reuse/family.coverage"
            printf 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n' > "$OUT/reuse/family.log"
            X="$OUT/candidate-selectors.json" P="$OUT/candidate-selector-provenance.json"
            sha256sum "$X" "$P" | awk '{print $1}' | tr '\n' ' ' > "$OUT/reuse/bundle.sha256"
            if reused_family_ok "$OUT/reuse" family; then exit 1; fi
        fi
        printf 'PASS selection=%s environment isolation, frozen input, launch routing\n' "$choice"
    )
done

# Full coherent profile: copied input is immutable and routed to every candidate, never controls.
(
    OUT="$suite/exact"; mkdir "$OUT"
    CANDIDATE_SELECTORS="$OUT/source.json"
    printf '%s\n' "$exact_json" > "$CANDIDATE_SELECTORS"
    original=$(sha256sum "$CANDIDATE_SELECTORS"); original=${original%% *}
    freeze_candidate_selectors
    jq -e --arg d "$original" --argjson expected "$exact_json" \
        '.input_sha256==$d and .selectors==$expected' "$OUT/candidate-selector-provenance.json" >/dev/null
    printf '{}\n' > "$CANDIDATE_SELECTORS"
    jq -e --argjson expected "$exact_json" '. == $expected' "$OUT/candidate-selectors.json" >/dev/null
    if (CANDIDATE_ENV=("changed")) 2>/dev/null; then exit 1; fi
    clear_specialize_environment
    for id in operator/check sanitizer/memcheck/check interleaving/bf16/off \
        boundary/bf16/off eos/bf16/off/first failure/bf16/off/forward \
        stack-sanitizer/fp8/auto/racecheck/family/coverage \
        quality/bf16/512/on quality/bf16/512/repeat quality/bf16/512/on-decode \
        quality/bf16/512/repeat-decode generation/bf16/story-128/on \
        quality/bf16/512/off quality/bf16/512/compare quality/bf16/512/compare-decode \
        generation/bf16/story-128/off; do
        run_command "$id" env
        [[ $COMMAND_RC == 0 ]]
        log="$OUT/${id//\//__}.log"
        for key in "${exact_keys[@]}"; do
            if candidate_launch "$id"; then grep -Fxq "$key=on" "$log"
            elif grep -q "^$key=" "$log"; then exit 1; fi
        done
    done
    mkdir -p "$OUT/reuse"
    if reused_family_ok "$OUT/reuse" family; then exit 1; fi
    printf 'PASS coherent profile routing and frozen provenance\n'
)

# Incomplete profiles and each incorrect value fail regardless of ordering.
for key in "${exact_keys[@]}"; do
    for operation in missing off boolean; do
        OUT=$(mktemp -d "$suite/dependency.XXXXXX")
        CANDIDATE_SELECTORS="$OUT/source.json"
        jq --arg key "$key" --arg operation "$operation" '
            if $operation == "missing" then del(.[$key])
            elif $operation == "off" then .[$key]="off"
            else .[$key]=true end' <<< "$exact_json" > "$CANDIDATE_SELECTORS"
        rc=0; (freeze_candidate_selectors) > "$OUT/precheck.log" 2>&1 || rc=$?
        [[ $rc == 2 && ! -e $OUT/candidate-selector-provenance.json ]]
    done
done
(
    OUT="$suite/canonical-conflict"; mkdir "$OUT"
    CANDIDATE_SELECTORS="$OUT/source.json"
    printf '%s\n' "$exact_json" > "$CANDIDATE_SELECTORS"
    BOUNDARY_TARGET_ARITHMETIC=on
    rc=0; (freeze_candidate_selectors) > "$OUT/precheck.log" 2>&1 || rc=$?
    [[ $rc == 2 && ! -e $OUT/candidate-selector-provenance.json ]]
)

# Every invalid input fails before any launch. JSON is data, never shell code.
for config in '{"MESH_SPECIALIZE_UNKNOWN":"on"}' \
    '{"MESH_SPECIALIZE_KV_DTYPE":"fp8"}' '{"MESH_SPECIALIZE_EXECUTION":"stream"}' \
    '{"MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED":"auto"}' \
    '{"MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED":true}' \
    '{"MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED":"on\\nMESH_SPECIALIZE_KV_DTYPE=fp8"}' \
    '[]' 'null' '"on"' '{} {}' '{' ''; do
    OUT=$(mktemp -d "$suite/invalid.XXXXXX")
    CANDIDATE_SELECTORS="$OUT/source.json"
    printf '%s\n' "$config" > "$CANDIDATE_SELECTORS"
    rc=0
    (freeze_candidate_selectors) > "$OUT/precheck.log" 2>&1 || rc=$?
    [[ $rc == 2 && ! -e $OUT/candidate-selector-provenance.json ]]
    printf 'PASS invalid configuration rejected: %q\n' "$config"
done

# Exercise actual quality/generation command builders with a CPU env fixture.
(
    OUT="$suite/arms"; mkdir "$OUT"
    CANDIDATE_SELECTORS="$OUT/source.json"
    jq --arg k "$selector" '. + {($k):"on"}' <<< "$exact_json" > "$CANDIDATE_SELECTORS"
    freeze_candidate_selectors
    clear_specialize_environment
    export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_KV_DTYPE=bf16
    printf '#!/usr/bin/env bash\nenv\n' > "$OUT/fixture-xtask"
    chmod +x "$OUT/fixture-xtask"
    X="$OUT/fixture-xtask" P=/unused ARTIFACT=/unused STREAMS=/unused ROOT=/unused
    CONTROL="$here/exact-control-env.json" COMPARATOR=/unused REFS=/unused
    precheck_control
    ROW_IDS=quality/bf16/512/off,quality/bf16/512/on,quality/bf16/512/repeat,quality/bf16/512/on-decode,quality/bf16/512/repeat-decode,generation/bf16/story-128/off,generation/bf16/story-128/on
    quality bf16 512
    generation bf16 story-128
    for prefix in quality__bf16__512 generation__bf16__story-128; do
        log="$OUT/${prefix}__off.log"
        if grep -q "^$selector=" "$log"; then exit 1; fi
        for key in "${exact_keys[@]}"; do
            if grep -q "^$key=" "$log"; then exit 1; fi
            grep -Fxq "$key=on" "$OUT/${prefix}__on.log"
        done
        while IFS= read -r pair; do grep -Fxq "$pair" "$log"; done < <(
            jq -r '.bf16|to_entries[]|"\(.key)=\(.value)"' "$CONTROL")
        grep -Fxq "$selector=on" "$OUT/${prefix}__on.log"
    done
    for arm in repeat on-decode repeat-decode; do
        grep -Fxq "$selector=on" "$OUT/quality__bf16__512__$arm.log"
        for key in "${exact_keys[@]}"; do grep -Fxq "$key=on" "$OUT/quality__bf16__512__$arm.log"; done
    done
    printf 'PASS actual quality and generation builders preserve exact controls\n'
)

# New default expectation is separate from selector bytes and never admits reuse.
(
    OUT="$suite/policy-default"; mkdir "$OUT"
    unset CANDIDATE_SELECTORS
    clear_specialize_environment
    ORDINARY_VERIFY_POLICY_EXPECTATION=ordinary-exact-default-v1
    ROW_IDS=quality/bf16/512/off,quality/bf16/512/on
    freeze_candidate_selectors
    freeze_ordinary_policy_expectation
    jq -e '. == {}' "$OUT/candidate-selectors.json" >/dev/null
    jq -e '.schema=="ordinary-verify-policy-expectation-v1" and
        .expectation=="ordinary-exact-default-v1"' "$OUT/ordinary-verify-policy-expectation.json" >/dev/null
    if reused_family_ok /absent family; then exit 1; fi
    for id in quality/bf16/512/off generation/bf16/story-128/off quality/bf16/512/on; do
        run_command "$id" env
        [[ $COMMAND_RC == 0 ]]
        for key in "${exact_keys[@]}"; do
            if [[ $id == */off ]]; then grep -Fxq "$key=off" "$OUT/${id//\//__}.log"
            elif grep -q "^$key=" "$OUT/${id//\//__}.log"; then exit 1; fi
        done
    done
)
for invalid in unknown startup explicit reuse racecheck; do
    (
        OUT="$suite/policy-$invalid"; mkdir "$OUT"
        unset CANDIDATE_SELECTORS
        clear_specialize_environment
        ORDINARY_VERIFY_POLICY_EXPECTATION=ordinary-exact-default-v1
        ROW_IDS=quality/bf16/512/on
        case $invalid in
            unknown) export ORDINARY_VERIFY_POLICY_EXPECTATION=other;;
            startup) export MESH_SPECIALIZE_GDN_VERIFY_MLP=off;;
            explicit) CANDIDATE_SELECTORS="$OUT/selectors.json"; printf '%s\n' "$exact_json" > "$CANDIDATE_SELECTORS";;
            reuse) export RACECHECK_REUSE_BF16_OFF=/retained/old;;
            racecheck) ROW_IDS=stack-sanitizer/bf16/off/racecheck;;
        esac
        rc=0
        (validate_ordinary_policy_expectation; freeze_candidate_selectors; freeze_ordinary_policy_expectation) \
            > "$OUT/rejection.log" 2>&1 || rc=$?
        [[ $rc == 2 && ! -e $OUT/ordinary-verify-policy-expectation.json ]]
    )
done
# Config policy binding is CPU admission only, never fresh family qualification.
(
    OUT="$suite/policy-config-binding"; mkdir "$OUT"
    printf '{}\n' > "$OUT/candidate-selectors.json"
    printf '{"selectors":{},"environment":{"canonical_target":"off"}}\n' > "$OUT/config.json"
    unset ORDINARY_POLICY_EXPECTATION
    racecheck_policy_config_matches "$OUT/config.json"
    jq '.ordinary_verify_policy_expectation=null' "$OUT/config.json" > "$OUT/null.json"
    racecheck_policy_config_matches "$OUT/null.json"
    ORDINARY_POLICY_EXPECTATION=ordinary-exact-default-v1
    if racecheck_policy_config_matches "$OUT/config.json"; then exit 1; fi
    jq '.ordinary_verify_policy_expectation="ordinary-exact-default-v1"' "$OUT/config.json" > "$OUT/new.json"
    if racecheck_policy_config_matches "$OUT/new.json"; then exit 1; fi
    printf '{"schema":"ordinary-verify-policy-expectation-v1","expectation":"ordinary-exact-default-v1"}\n' \
        > "$OUT/ordinary-verify-policy-expectation.json"
    racecheck_policy_config_matches "$OUT/new.json"
    for mutation in '.ordinary_verify_policy_expectation="other"' \
        '.ordinary_verify_policy_expectation=null' \
        '.selectors={"MESH_SPECIALIZE_GDN_CANONICAL_INPUT":"on"}' \
        '.environment.canonical_target="on"'; do
        jq "$mutation" "$OUT/new.json" > "$OUT/bad.json"
        if racecheck_policy_config_matches "$OUT/bad.json"; then exit 1; fi
    done
    for mutation in '.schema="other"' '.expectation=null' '.unexpected=true'; do
        jq "$mutation" "$OUT/ordinary-verify-policy-expectation.json" > "$OUT/mutated.json"
        cp "$OUT/ordinary-verify-policy-expectation.json" "$OUT/saved.json"
        cp "$OUT/mutated.json" "$OUT/ordinary-verify-policy-expectation.json"
        if racecheck_policy_config_matches "$OUT/new.json"; then exit 1; fi
        cp "$OUT/saved.json" "$OUT/ordinary-verify-policy-expectation.json"
    done
    unset ORDINARY_POLICY_EXPECTATION
    if racecheck_policy_config_matches "$OUT/new.json"; then exit 1; fi
)
# Real admission validator + fake CPU replay. No family or GPU process runs.
python3 - "$here" "$suite" <<'PYFRESH_TEST'
import importlib.util,json,os,subprocess,sys
from pathlib import Path
here,suite=(Path(value).resolve() for value in sys.argv[1:]);sys.path.insert(0,str(here/'racecheck-validation'))
spec=importlib.util.spec_from_file_location('runner_admission_fixture',here/'racecheck-validation/test_fresh_admission.py')
test=importlib.util.module_from_spec(spec);spec.loader.exec_module(test)
fixture=test.AdmissionTest('test_synthetic_success_replays_both_and_cli_preserves_origin');fixture.setUp()
try:
    a=test.a;root=fixture.base/'runner';root.mkdir();modelroot=fixture.base/'runner-root';(modelroot/'inputs').mkdir(parents=True)
    oldprompt=fixture.fixture.roles['prompt'];prompt=modelroot/'inputs/wiki-32k.txt';prompt.write_bytes(oldprompt.read_bytes())
    fixture.fixture.roles['prompt']=prompt
    # Rebind only fixture provenance to the runner's real fixed prompt layout.
    for path in fixture.root.glob('*.command'):
        path.write_text(path.read_text().replace(str(oldprompt),str(prompt)))
    fixture.current['inputs']['prompt']=fixture.ref(prompt)
    receipt=Path(fixture.request['product_build_receipt']['path'])
    receipt.write_text(receipt.read_text().replace(str(oldprompt),str(prompt)))
    fixture.request['product_build_receipt']=fixture.ref(receipt)
    fixture.review['bindings']['product_build_receipt']=fixture.request['product_build_receipt']
    for name in ('config','manifest','families'):
        path=Path(fixture.request[name]['path']);value=json.loads(path.read_bytes());cfg=value if name=='config' else value['config']
        cfg['inputs']['prompt']=fixture.ref(prompt);path.write_text(json.dumps(value))
    fixture.refresh_collection();fixture.reseal_sidecars()
    path=Path(fixture.request['families']['path']);families=json.loads(path.read_bytes())
    for family in families['families']:
        for key in ('race_command','coverage_command'):family[key]=fixture.ref(Path(family[key]['path']))
    path.write_text(json.dumps(families));fixture.reseal_sidecars()
    request=fixture.path;digest=a.reuse.file_hash(request)
    env=dict(os.environ,HERE=str(here),OUTBASE=str(root),REQUEST=str(request),EXPECTED=digest,MODELROOT=str(modelroot),
        X=fixture.current['inputs']['xtask']['path'],P=fixture.current['inputs']['ptx']['path'],ARTIFACT=fixture.current['inputs']['model']['path'],
        SANITIZER=fixture.current['tools']['sanitizer']['path'],RACECHECK_PROFILER=fixture.current['tools']['profiler']['path'],
        RACECHECK_DISASSEMBLER=fixture.current['tools']['disassembler']['path'],RACECHECK_REPLAY=fixture.current['tools']['replay']['path'],
        GPUXML=fixture.current['gpu_identity']['path'])
    script='''set -euo pipefail
here=$HERE; source "$here/run-qualification.sh"
ROOT=$MODELROOT; OUT=$OUTBASE/$CASE; mkdir "$OUT"
printf '{}\\n' > "$OUT/candidate-selectors.json"
printf '{"schema":"ordinary-verify-policy-expectation-v1","expectation":"ordinary-exact-default-v1"}\\n' > "$OUT/ordinary-verify-policy-expectation.json"
ORDINARY_VERIFY_POLICY_EXPECTATION=ordinary-exact-default-v1; ORDINARY_POLICY_EXPECTATION=$ORDINARY_VERIFY_POLICY_EXPECTATION
ROW_IDS=stack-sanitizer/bf16/off/racecheck
FRESH_RACECHECK_REQUEST_BF16_OFF=$REQUEST; FRESH_RACECHECK_REQUEST_SHA256_BF16_OFF=$EXPECTED
case $CASE in
    badhash) FRESH_RACECHECK_REQUEST_SHA256_BF16_OFF=$(printf '0%.0s' {1..64});;
    missinghash) unset FRESH_RACECHECK_REQUEST_SHA256_BF16_OFF;;
    emptyrequest) FRESH_RACECHECK_REQUEST_BF16_OFF=;;
    nopolicy) unset ORDINARY_VERIFY_POLICY_EXPECTATION ORDINARY_POLICY_EXPECTATION;;
    conflict) RACECHECK_REUSE_BF16_OFF=/old;;
    sidecar) RACECHECK_CONFIG_BF16_OFF=/old;;
    wrongproduct) X=$P;;
    wrongtool) RACECHECK_PROFILER=$P;;
    wrongpartition) ROW_IDS=stack-sanitizer/fp8/off/racecheck;;
    unknownenv) FRESH_RACECHECK_REQUEST_OTHER=/old;;
esac
: > "$OUT/inputs.sha256"; : > "$OUT/rows.jsonl"
run_command() { printf 'UNEXPECTED_COMMAND_BEFORE_PREFLIGHT\\n' >&2; exit 88; }
validate_ordinary_policy_expectation; fresh_racecheck_freeze
if [[ $CASE == success || $CASE == wronggpu ]]; then
    if [[ $CASE == wronggpu ]]; then sed 's/<uuid>fixture/<uuid>other/' "$GPUXML" > "$OUT/wrong-gpu.xml"; GPUXML=$OUT/wrong-gpu.xml; fi
    run_command() {
        local id=$1; shift
        printf '%q ' "$@" > "$OUT/${id//\\//__}.command"; printf '\\n' >> "$OUT/${id//\\//__}.command"
        COMMAND_RC=0
        case $id in
            */current-identity) cp "$GPUXML" "$OUT/${id//\\//__}.log";;
            */admission) "$@" > "$OUT/${id//\\//__}.log" 2>&1 || COMMAND_RC=$?;;
            *) printf 'NATIVE_FAMILY_FALLBACK\\n' >&2; exit 88;;
        esac
    }
    stack_racecheck_union bf16 off
    if [[ $CASE == success ]]; then
        jq -e '.passed==true and .exit_code==0 and .admission_exit_code==0 and .evidence_origin=="precollected-native" and .execution_in_this_run==false and
            (.admission_command_sha256|length)==64 and (.original_statuses|length)>0' "$OUT/rows.jsonl" >/dev/null
    else jq -e '.passed==false and .exit_code==2 and .admission_exit_code==null' "$OUT/rows.jsonl" >/dev/null; fi
fi
'''
    for case in ('badhash','missinghash','emptyrequest','nopolicy','conflict','sidecar','wrongproduct','wrongtool',
                 'wrongpartition','unknownenv','success','wronggpu'):
        result=subprocess.run(['bash','-c',script],env=dict(env,CASE=case),capture_output=True,text=True)
        assert result.returncode==(0 if case in ('success','wronggpu') else 2),(case,result.returncode,result.stderr)
        assert 'NATIVE_FAMILY_FALLBACK' not in result.stderr and 'UNEXPECTED_COMMAND_BEFORE_PREFLIGHT' not in result.stderr
    assert (fixture.base/'replay-calls').exists()
    original=request.read_bytes();value=json.loads(original);value['unknown']=True;request.write_text(json.dumps(value))
    result=subprocess.run(['bash','-c',script],env=dict(env,CASE='unknownrequest',EXPECTED=a.reuse.file_hash(request)),capture_output=True,text=True)
    assert result.returncode==2 and 'UNEXPECTED_COMMAND_BEFORE_PREFLIGHT' not in result.stderr,(result.returncode,result.stderr)
    request.write_bytes(original)
    status=fixture.root/'kernel.exit';status.write_text('7\n');fixture.fixture.refresh();fixture.refresh()
    result=subprocess.run(['bash','-c',script],env=dict(env,CASE='originalfailure',EXPECTED=a.reuse.file_hash(request)),capture_output=True,text=True)
    assert result.returncode==2 and 'UNEXPECTED_COMMAND_BEFORE_PREFLIGHT' not in result.stderr,(result.returncode,result.stderr)
finally:fixture.doCleanups()
print('FRESH_RUNNER_PREFLIGHT_AND_DISPATCH_FIXTURES_PASS_NO_GPU')
PYFRESH_TEST
inventory > "$suite/required-rows.txt"
jq -Rn '[inputs]|length==406 and (unique|length)==406' < "$suite/required-rows.txt" | jq -e . >/dev/null
printf 'QUALIFICATION_SELECTOR_CONTRACT_TESTS_PASS evidence=%s\n' "$suite"
