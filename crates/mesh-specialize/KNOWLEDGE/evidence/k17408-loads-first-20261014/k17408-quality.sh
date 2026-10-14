#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/home/ndizazzo/dev/mesh/worktrees/residual-operator-build-20261014.okOkiL
out=$R/quality-a
[[ -d $R && ! -e $out && ! -L $out ]] || exit 2
mkdir "$out"
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
child_pid=
group_receipt=
lock_held=false
export PYTHONDONTWRITEBYTECODE=1

evidence() {
python3 - "$R" "$1" <<'PY'
import sys,json,hashlib,re,math,importlib.util
from pathlib import Path
r=Path(sys.argv[1]); out=r/'quality-a'; action=sys.argv[2]
def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def load(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
if action=='init':
 xt=r/'bundle/xtask'; pt=r/'bundle/probes.ptx'
 expected=['3b13643ada2d9292f8cd7f31e71017d77b7e77111a6a813a891416cdc52f90b0','08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb']
 actual=[sha(xt),sha(pt)]
 write('hash-preflight.json',{'expected':expected,'actual':actual})
 if actual!=expected: raise SystemExit('ABORT: xtask/PTX SHA256 mismatch')
 model='/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
 w=Path('/home/ndizazzo/dev/mesh/worktrees/w77-identity-20261013.59Ofd9')
 old=load(w/'manifest.json'); inputs={}
 for n in (512,2048):
  entry=next(c for c in old['cases'] if c['prompt_tokens']==n)
  p=Path(entry['tokens'])
  if not p.exists():
   work=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927')
   prompts=load(work/'matched-prompts.json')['prompts']
   item=next(x for x in prompts if x['token_count']==n)
   p=out/f'input-{n}.txt'; p.write_text(','.join(map(str,item['tokens']))+'\n')
  ids=[int(x) for x in p.read_text().strip().split(',')]
  assert len(ids)==n and all(0<=x<=0xffffffff for x in ids)
  if p==Path(entry['tokens']): assert sha(p)==entry['tokens_sha256']
  inputs[n]=(str(p),sha(p))
 src=r/'src/crates/mesh-specialize/src/packages/qwen3_8_27b/model_score.rs'
 maximum=int(re.search(r'pub const MAX_CONTEXT: usize = (\d+);',src.read_text())[1])
 streams='/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json'
 lengths=[{'id':x['id'],'tokens':len(x['tokens'])} for x in load(streams)['streams']]
 roles={role:{'xtask':str(xt),'xtask_sha256':actual[0],'ptx':str(pt),'ptx_sha256':actual[1],
  'revision':'same-binary-k17408','flag':None if role=='off' else 'loads-first'} for role in ('off','on')}
 cases=[]
 for n in (512,2048):
  for kv in ('bf16','fp8'):
   for mode in ('off','mtp1','mtp4'):
    ident=f'{n}-{kv}-{mode}'; p,h=inputs[n]
    case={'id':ident,'tokens':p,'tokens_sha256':h,'prompt_tokens':n,'output_tokens':256,'kv':kv,'mode':mode,
     'order':['off','on'] if len(cases)%2==0 else ['on','off'],'roles':{}}
    for role in case['order']:
     env=['CUDA_VISIBLE_DEVICES=0',f'MESH_SPECIALIZE_SPECULATION={mode}',f'MESH_SPECIALIZE_KV_DTYPE={kv}']
     if role=='on': env+=['MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN=loads-first']
     argv=['env',*env,'timeout','--foreground','--kill-after=30s','1500',str(xt),'specialize','qwen-model-bench','--artifact',model,'--tokens','@'+p,'--output-tokens','256','--repetitions','1','--ptx',str(pt),'--device','0','--output',str(out/f'{ident}.{role}.json')]
     case['roles'][role]={'argv':argv,'log':str(out/f'{ident}.{role}.log')}
    cases.append(case)
 windows=[]
 for index,(c,s) in enumerate(((4096,2048),(8192,4096))):
  reason=f'--context {c} is unsupported: scoring is limited to 2..={maximum} until chunked prefill exists' if c>maximum else None
  if reason is None and any(x['tokens']<c for x in lengths): reason='streams too short for requested window'
  win={'context':c,'stride':s,'allowed':reason is None,'failure':reason,'roles':{},'order':['off','on'] if index%2==0 else ['on','off']}
  for role in ('off','on'):
   env=['CUDA_VISIBLE_DEVICES=0','MESH_SPECIALIZE_SCORE_LOGITS_HASH=on']
   if role=='on': env+=['MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN=loads-first']
   dest=out/f'score-{role}'/str(c)
   argv=['env',*env,'systemd-run','--user','--scope','-p','MemoryMax=16G','timeout','--kill-after=30s','7200',str(xt),'specialize','qwen-model-score','--artifact',model,'--streams',streams,'--context',str(c),'--stride',str(s),'--ptx',str(pt),'--device','0','--output',str(dest)]
   win['roles'][role]={'argv':argv,'output':str(dest),'log':str(out/f'score-{c}.{role}.log')}
  windows.append(win)
 checker=r/'src/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/w77_check.py'
 write('manifest.json',{'schema':'k17408-quality-v1','model':{'path':model,'sha256':sha(model)},'roles':roles,'cases':cases,'score_windows':windows,'streams':{'path':streams,'sha256':sha(streams),'lengths':lengths},'score_max_context':maximum,'score_source':str(src),'score_source_sha256':sha(src),'checker':str(checker),'checker_sha256':sha(checker),'environment_policy':'unset every inherited MESH_SPECIALIZE_* before each role; FP8_ADD_DECODE unset (default static)','process_wrapper':'setsid bash writes PGID then exec argv; TERM/KILL/reap on EXIT','score_semantics':'fresh state per window; stride in 1..context; fixed-window truncated-context causal NLL; PPL=exp(mean_nll)'})
 print(f'Prepared 12 identity cases; score MAX_CONTEXT={maximum}',flush=True)
else:
 if not (out/'manifest.json').exists():
  write('identity.json',{'cases':[],'failure':'manifest initialization failed'})
  write('score-compare.json',{'windows':[],'failure':'manifest initialization failed'})
  write('result.json',{'token_identity':'FAIL','score_4096':'FAIL','score_8192':'FAIL','overall':'FAIL'})
  sys.exit(0)
 m=load(out/'manifest.json'); spec=importlib.util.spec_from_file_location('w77_check',m['checker']); mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
 pairs=[]
 for c in m['cases']:
  arrays={}; errors=[]; capacities=[]
  for role in ('off','on'):
   try:
    report=mod.read_json(out/f'{c["id"]}.{role}.json'); receipt=mod.read_json(out/f'{c["id"]}.{role}.run.json')
    expected=dict(c,rc=0,input=[int(x) for x in Path(c['tokens']).read_text().strip().split(',')],model_sha256=m['model']['sha256'],**{k:m['roles'][role][k] for k in ('revision','xtask_sha256','ptx_sha256')})
    arrays[role]=mod.check_role(report,receipt,expected); capacities.append(report['configured_capacity'])
   except Exception as e: errors.append(f'{role}: {e}')
  first=None; compared=0; equal=False
  if len(arrays)==2:
   compared=min(map(len,arrays.values())); equal=arrays['off']==arrays['on']
   first=next(({'index':i,'off':a,'on':b} for i,(a,b) in enumerate(zip(arrays['off'],arrays['on'])) if a!=b),None)
   if not equal: errors.append('generated token arrays differ')
  if len(capacities)==2 and capacities[0]!=capacities[1]: errors.append('paired capacity differs')
  pairs.append({'case':c['id'],'identical':equal,'count_compared':compared,'first_divergence_index':None if first is None else first['index'],'first_divergence':first,'valid':equal and not errors,'failures':errors})
 windows=[]; result={'token_identity':'PASS' if all(x['valid'] for x in pairs) else 'FAIL'}
 for w in m['score_windows']:
  item={'context':w['context'],'stride':w['stride'],'status':'FAIL','failure':w['failure'],'off':None,'on':None,'delta_nll':None,'delta_ppl':None,'logits_hash_equal':None}
  if w['allowed']:
   try:
    reports={role:load(Path(w['roles'][role]['output'])/'manifest.json') for role in ('off','on')}
    for role,q in reports.items():
     assert q['all_passed'] is True
     assert load(out/f'score-{w["context"]}.{role}.run.json')['rc']==0
     n=q['overall']['mean_nll']; item[role]={'nll':n,'ppl':math.exp(n),'scored_tokens':q['overall']['scored_tokens']}
    hashes={role:{x['id']:x['full_logits_sha256'] for x in q['streams']} for role,q in reports.items()}
    assert all(h for hs in hashes.values() for h in hs.values())
    item['logits_hash_equal']=hashes['off']==hashes['on']; item['delta_nll']=item['on']['nll']-item['off']['nll']; item['delta_ppl']=item['on']['ppl']-item['off']['ppl']
    item['status']='IDENTICAL' if item['logits_hash_equal'] and item['delta_nll']==0 else f'DELTA({item["delta_nll"]!r})'
   except Exception as e: item['failure']=str(e)
  result[f'score_{w["context"]}']=item['status']; windows.append(item)
 result['overall']='PASS' if result['token_identity']=='PASS' and all(x['status']=='IDENTICAL' for x in windows) else 'FAIL'
 if (out/'cleanup.json').exists() and not load(out/'cleanup.json')['restored']: result['overall']='FAIL'
 write('identity.json',{'cases':pairs}); write('score-compare.json',{'max_context':m['score_max_context'],'windows':windows}); write('result.json',result)
 print(json.dumps(result),flush=True)
PY
}

stop_owned_group() {
  local group attempt
  if [[ -z $child_pid ]]; then return 0; fi
  while [[ ! -s $group_receipt ]] && kill -0 "$child_pid" 2>/dev/null; do sleep 0.01; done
  if [[ -s $group_receipt ]]; then
    group=$(< "$group_receipt")
    kill -TERM -- "-$group" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      if ! kill -0 -- "-$group" 2>/dev/null; then break; fi
      sleep 1
    done
    if kill -0 -- "-$group" 2>/dev/null; then kill -KILL -- "-$group" 2>/dev/null || true; fi
    wait "$child_pid" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      if ! kill -0 -- "-$group" 2>/dev/null; then return 0; fi
      sleep 1
    done
    return 1
  fi
  wait "$child_pid" 2>/dev/null || true
  return 0
}

cleanup() {
  local rc=$? stopped=true restored=true code=000 index attempt state
  trap - EXIT; trap '' INT TERM; set +e
  stop_owned_group || stopped=false
  child_pid=
  if [[ $lock_held == true && $stopped == true ]]; then
    for index in "${!initial[@]}"; do
      if [[ ${initial[$index]} == active ]]; then
        systemctl --user start "${units[$index]}" >> "$out/services.log" 2>&1 || restored=false
      fi
    done
    for ((attempt=0; attempt<120; attempt++)); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if [[ $code == 200 ]]; then break; fi
      sleep 1
    done
    if [[ ${initial[0]:-} == active && $code != 200 ]]; then restored=false; fi
    for index in "${!initial[@]}"; do
      state=$(systemctl --user is-active "${units[$index]}")
      if [[ $state != "${initial[$index]}" ]]; then restored=false; fi
      printf '%s %s\n' "${units[$index]}" "$state" >> "$out/services-after.txt"
    done
  fi
  if [[ $stopped != true ]]; then restored=false; fi
  if [[ $restored != true ]]; then rc=99; fi
  jq -n --argjson rc "$rc" --argjson restored "$restored" --argjson stopped "$stopped" --arg health "$code" --argjson before "$(jq -c . "$out/services-before.json" 2>/dev/null || printf '{}')" \
    '{rc:$rc,restored:$restored,owned_processes_stopped:$stopped,health_http:($health|tonumber),services_before:$before}' > "$out/cleanup.json"
  evidence final > "$out/final-check.log" 2>&1 || rc=99
  if [[ $(jq -r .overall "$out/result.json") != PASS && $rc == 0 ]]; then rc=1; fi
  jq -n --argjson rc "$rc" --argjson restored "$restored" --arg health "$code" \
    '{rc:$rc,exit_code:$rc,restored:$restored,health_http:($health|tonumber)}' > "$out/task-exit.json"
  printf 'Quality task finished rc=%s health=%s restored=%s\n' "$rc" "$code" "$restored"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || exit 2
lock_held=true
evidence init
for unit in "${units[@]}"; do
  state_rc=0; state=$(systemctl --user is-active "$unit") || state_rc=$?
  case "$state:$state_rc" in active:0|inactive:3|failed:3) initial+=("$state");; *) exit 2;; esac
done
jq -n --arg ninfer "${initial[0]}" --arg comfy "${initial[1]}" '{"ninfer-qwen38.service":$ninfer,"battlecity-comfy.service":$comfy}' > "$out/services-before.json"
for index in "${!units[@]}"; do
  if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}" >> "$out/services.log" 2>&1; fi
done
for ((attempt=0; attempt<30; attempt++)); do
  nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$out/gpu0-compute-apps.txt"
  if [[ ! -s $out/gpu0-compute-apps.txt ]]; then break; fi
  sleep 1
done
[[ ! -s $out/gpu0-compute-apps.txt ]] || { printf 'FAIL: GPU0 compute apps remain\n'; exit 2; }

run_role() {
  local id=$1 role=$2 query=$3 rc=0
  local -a argv
  while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
  mapfile -t argv < <(jq -r "$query | .argv[]" "$out/manifest.json")
  group_receipt=$out/$id.$role.pgid
  printf 'RUN %s %s %s\n' "$id" "$role" "$(date -Is)"
  setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$group_receipt" "${argv[@]}" > "$out/$id.$role.log" 2>&1 &
  child_pid=$!
  wait "$child_pid" || rc=$?
  stop_owned_group || rc=99
  child_pid=
  jq --arg id "$id" --arg role "$role" --argjson rc "$rc" \
    '{rc:$rc,revision:.roles[$role].revision,xtask_sha256:.roles[$role].xtask_sha256,ptx_sha256:.roles[$role].ptx_sha256} + ((.cases[]|select(.id==$id))|{tokens_sha256,kv,mode})' "$out/manifest.json" > "$out/$id.$role.run.json"
  printf 'DONE %s %s rc=%s\n' "$id" "$role" "$rc"
  return 0
}
for ((i=0; i<12; i++)); do
  id=$(jq -r ".cases[$i].id" "$out/manifest.json")
  mapfile -t roles < <(jq -r ".cases[$i].order[]" "$out/manifest.json")
  for role in "${roles[@]}"; do run_role "$id" "$role" ".cases[$i].roles.$role"; done
done
for role in off on; do mkdir "$out/score-$role"; done
for ((i=0; i<2; i++)); do
  context=$(jq -r ".score_windows[$i].context" "$out/manifest.json")
  if [[ $(jq -r ".score_windows[$i].allowed" "$out/manifest.json") != true ]]; then
    failure=$(jq -r ".score_windows[$i].failure" "$out/manifest.json")
    printf 'FAIL: %s\n' "$failure"
    for role in off on; do
      mkdir "$out/score-$role/$context"
      jq -n --arg error "$failure" '{all_passed:false,executed:false,error:$error}' > "$out/score-$role/$context/not-run.json"
      printf '%s\n' "$failure" > "$out/score-$context.$role.log"
    done
  else
    mapfile -t roles < <(jq -r ".score_windows[$i].order[]" "$out/manifest.json")
    for role in "${roles[@]}"; do run_role "score-$context" "$role" ".score_windows[$i].roles.$role"; done
  fi
done
