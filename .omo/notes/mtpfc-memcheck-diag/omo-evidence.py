import json,os,re,struct,difflib,hashlib
E='/data/parity4-evidence-20261025'; R='/home/ndizazzo/dev/mesh/worktrees/parity4-20261025'
runs={'mtpfc auto-synccheck':E+'/mtpfc-san-20261030/auto-synccheck','mtpfc auto-racecheck':E+'/mtpfc-san-20261030/auto-racecheck',
 'mtpfc auto-memcheck':E+'/mtpfc-san-20261030/auto-memcheck','mtpfc off-synccheck':E+'/mtpfc-san-20261030/off-synccheck',
 'mtpfc off-racecheck':E+'/mtpfc-san-20261030/off-racecheck','mtpfc off-memcheck':E+'/mtpfc-san-20261030/off-memcheck',
 'vattn auto-synccheck':E+'/vattnfix3-20261030/san-auto-synccheck','vattn auto-memcheck':E+'/vattnfix3-20261030/san-auto-memcheck'}
def load(blob):
    m=json.load(open(blob['path'])); base=os.path.dirname(blob['path'])
    return b''.join(open(f"{base}/{ch['sha256']}-chunk",'rb').read() for ch in m)
def reg(b,name): return [x for x in b['target']['regions'] if x['range']['name']==name][0]
print('## 1. Per-trial boundary-0 digests (target chunk 0, rows 0..2047, before any draft work)')
for k,d in runs.items():
    c=json.load(open(d+'/case-0000.json'))
    for p in ['run','skip']:
        b=c[p]['boundaries'][0]
        print(f"{k:22s} {p:4s} all_passed={c['all_passed']} hidden={b['hidden']['sha256'][:12]} L62.rec={reg(b,'layers.62.gdn.recurrent')['data']['sha256'][:12]} L63.k={reg(b,'layers.63.attention.k')['data']['sha256'][:12]} ids16={c[p]['continuation']['speculative_ids']==c['skip']['continuation']['speculative_ids']}")
c=json.load(open(runs['mtpfc auto-memcheck']+'/case-0000.json'))
r,s=c['run']['boundaries'][0],c['skip']['boundaries'][0]
print('\n## 2. Failing case: run vs skip at boundary 0')
print('error:',c['error'])
print('body_entries identical:',r['dispatch']['body_entries']==s['dispatch']['body_entries'],'count',len(r['dispatch']['body_entries']))
print('native_mtp kernels in boundary 0/1 body:',[e for b in c['run']['boundaries'][:2] for e in b['dispatch']['body_entries'] if 'mtp' in e])
names=[x['range']['name'] for x in r['target']['regions']]
print('differing target regions:',[n for n,a,b in zip(names,r['target']['regions'],s['target']['regions']) if a['data']['sha256']!=b['data']['sha256']],'of',len(names))
h0=load(r['hidden']);h1=load(s['hidden'])
rows=sorted(set(i//10240 for i in range(len(h0)) if h0[i]!=h1[i])); print('hidden rows differing:',len(rows),'first',rows[0],'last',rows[-1],'(row 304 = GDN chunk 304/16 =',304/16,')')
A=load(reg(r,'layers.62.gdn.recurrent')['data']);B=load(reg(s,'layers.62.gdn.recurrent')['data'])
fa=struct.unpack(f'{len(A)//4}f',A);fb=struct.unpack(f'{len(B)//4}f',B)
nd=[i for i in range(len(fa)) if fa[i]!=fb[i]]
print('L62 recurrent FP32 values differing:',len(nd),'max abs diff',max(abs(fa[i]-fb[i]) for i in nd),'max |value|',max(abs(x) for x in fb),'NaN',sum(x!=x for x in fa))
print('per-value-head differing counts (16384 each):',[sum(1 for i in range(h*16384,(h+1)*16384) if fa[i]!=fb[i]) for h in range(48)])
print('L62 history equal:',reg(r,'layers.62.gdn.history')['data']['sha256']==reg(s,'layers.62.gdn.history')['data']['sha256'])
print('\n## 3. PTX: boundary-0 body kernels, mtpfc vs vattn bundle')
def entries(p):
    t=open(p).read(); out={}
    for m in re.finditer(r'\.visible \.entry (\w+)\(', t):
        st=m.start(); out[m.group(1)]=t[st:t.find('\n}\n',st)]
    return out
a=entries(R+'/helper-mtpfc-gates/probes.ptx'); v=entries(R+'/helper-vattn-gates/probes.ptx')
print('entries only in mtpfc:',sorted(set(a)-set(v)))
for k in sorted(set(r['dispatch']['body_entries'])):
    if a[k]==v[k]: continue
    d=[l for l in difflib.unified_diff(v[k].splitlines(),a[k].splitlines(),lineterm='',n=0) if l[:1] in '+-' and not l.startswith(('+++','---'))]
    labelonly=all(re.sub(r'\$L__BB\d+_','$L__BB_',l[1:]) in [re.sub(r'\$L__BB\d+_','$L__BB_',x[1:]) for x in d if x[0]!=l[0]] for l in d)
    print(f'{k}: {len(d)} diff lines, label-renumbering only={labelonly}')
