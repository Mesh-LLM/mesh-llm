import json,sys
from pathlib import Path
o=Path(sys.argv[1])
def load(n):
 p=o/n
 return json.loads(p.read_text()) if p.exists() else None
def san(g):
 q=load(f'san-racecheck-{g}.qualification.json')
 return 'PASS' if q and q['pass'] else 'FAIL' if q else 'NOTRUN'
ids=[load(f'pair-{n}-{r}.identity.json') for r in range(1,8) for n in (512,8192,32767)]
identity='PASS' if all(q and q['equal'] for q in ids) else 'FAIL' if any(ids) else 'NOTRUN'
gate=load('gate.json'); cleanup=load('cleanup.json')
timing='PASS' if gate and gate.get('verdict')=='PASS' and gate.get('complete') is True and load('report-exit.json')==0 and load('gate-exit.json')==0 else 'FAIL' if gate else 'NOTRUN'
result=dict(racecheck_graph=san('auto'),racecheck_eager=san('off'),identity=identity,timing_gate=timing)
result['promotion']=all(v=='PASS' for v in result.values()) and bool(cleanup and cleanup['restored'])
result['identity_pairs']=ids
(o/'result.json').write_text(json.dumps(result,indent=2)+'\n')
