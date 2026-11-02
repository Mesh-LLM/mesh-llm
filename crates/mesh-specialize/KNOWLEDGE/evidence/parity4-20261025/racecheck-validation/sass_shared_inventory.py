#!/usr/bin/env python3
"""Offline static SASS candidates, not driver-JIT or native coverage evidence."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

SECTION=re.compile(r'^\s*\.section\s+\.text\.([^,\s]+),')
ANY_SECTION=re.compile(r'^\s*\.section\s+')
SIZE=re.compile(r'^\s*\.size\s+([^,\s]+),\(\s*([^\s]+)\s+-\s+([^\s)]+)\s*\)\s*$')
LABEL=re.compile(r'^([^\s:]+):\s*$')
INSN=re.compile(r'^\s*/\*([0-9A-Fa-f]+)\*/\s*(?:(@!?[A-Za-z0-9_]+)\s+)?([A-Z][A-Z0-9_.]*)\b.*;\s*$')
ENTRY=re.compile(r'^\s*(?:\.visible\s+)?\.entry\s+([^\s(]+)\s*\(')
KNOWN={'LDS','STS','LDSM','STSM','ATOMS','LDGSTS'}
# These occurred in the supplied disassemblies, but are not in the historical
# six-opcode rule. Keep them unresolved rather than silently excluding them.
AMBIGUOUS={'LD','ST','ATOM','UTMALDG'}
NONSHARED={'LDC','LDCU','LDG','LDL','STG','STL','LDGDEPBAR','REDUX'}


def need(condition,message):
    if not condition: raise ValueError(message)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def parse_sass(path):
    sections={}; current=None; label=None; size=None; seen_size=False; last_newline=True; labels=set(); ends=[]
    def close():
        nonlocal current,label,size,seen_size,labels,ends
        if current is not None:
            need(seen_size and size is None and all(end in labels for end in ends), 'unclosed function/section '+current['symbol'])
            need(current['functions'] and all(fn['instruction_count']>0 for fn in current['functions']), 'empty function in '+current['symbol'])
        current=None;label=None;size=None;seen_size=False;labels=set();ends=[]
    with path.open(encoding='utf-8') as f:
        for lineno,line in enumerate(f,1):
            last_newline=line.endswith('\n')
            sec=SECTION.match(line)
            if sec:
                close();name=sec.group(1);need(name not in sections,'duplicate text section: '+name)
                current={'symbol':name,'functions':[],'instruction_count':0,'shared_accesses':[],'unknown_unclassified':[],'mnemonics':{}}
                sections[name]=current;continue
            if ANY_SECTION.match(line): close();continue
            if current is None: continue
            m=SIZE.match(line)
            if m:
                need(size is None,'overlapping function declaration at line '+str(lineno)+' section '+current['symbol'])
                need(m.group(1)==m.group(3),'mismatched function size')
                size=(m.group(1),m.group(2));ends.append(m.group(2));continue
            m=LABEL.match(line.strip())
            if m:
                token=m.group(1);labels.add(token)
                if size and token==size[0]:
                    need(all(fn['symbol']!=token for fn in current['functions']), 'duplicate function: '+token)
                    label={'symbol':token,'instruction_count':0};current['functions'].append(label);size=None;seen_size=True;continue
                continue
            if re.match(r'^\s*/\*[0-9A-Fa-f]+\*/',line):
                m=INSN.match(line)
                need(m is not None and label is not None,'malformed instruction at line '+str(lineno))
                pc=int(m.group(1),16);opcode=m.group(3);base=opcode.split('.')[0]
                label['instruction_count']+=1;current['instruction_count']+=1
                current['mnemonics'][opcode]=current['mnemonics'].get(opcode,0)+1
                rec=dict(function=label['symbol'],pc=f'0x{pc:x}',mnemonic=opcode,predicate=m.group(2))
                if base in KNOWN:
                    rec['class']=base; current['shared_accesses'].append(rec)
                elif base in AMBIGUOUS or (base.startswith(('LD','ST','ATOM','RED','CP','TMA','UTMA')) and base not in NONSHARED):
                    rec['class']='unknown_memory'; current['unknown_unclassified'].append(rec)
        need(last_newline,'truncated SASS final line')
    close();need(bool(sections),'no text sections');return sections


def parse_ptx(path):
    entries=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            m=ENTRY.match(line)
            if m: entries.append(m.group(1))
    need(bool(entries) and len(entries)==len(set(entries)),'missing or duplicate PTX entries')
    return entries


def main():
    if len(sys.argv)!=4 or any(not x.startswith('/') for x in sys.argv[1:]):
        print('usage: sass_shared_inventory.py ABS_SASS ABS_PTX NEW_ABS_JSON',file=sys.stderr);return 2
    sass,ptx,out=map(Path,sys.argv[1:]); script=Path(__file__).resolve()
    try:
        need(sass==sass.resolve(strict=True) and ptx==ptx.resolve(strict=True),'inputs must be canonical')
        need(out.parent==out.parent.resolve(strict=True) and not out.exists() and not out.is_symlink(),'output must be fresh')
        need(out not in (sass,ptx,script),'output overlaps input')
        before={str(path):digest(path) for path in (sass,ptx,script)}
        sections=parse_sass(sass); entries=parse_ptx(ptx)
        missing=sorted(set(entries)-sections.keys());need(not missing,'PTX entries missing SASS sections: '+repr(missing))
        for name in entries:
            need(sections[name]['functions'][0]['symbol']==name,'PTX entry is not leading section function: '+name)
        extra=sorted(sections.keys()-set(entries))
        after={str(path):digest(path) for path in (sass,ptx,script)};need(before==after,'input changed while parsing')
        output={'schema':'offline-sass-shared-inventory-v1','inputs_sha256':before,
                'scope':'static supplied disassembly; not driver JIT or observed execution',
                'independently_reviewed':False,'native_qualification':False,
                'complete':False,'entry_count':len(entries),'section_count':len(sections),
                'extra_sass_sections':extra,'extra_section_records':[sections[name] for name in extra],'unknown_unclassified_count':sum(len(s['unknown_unclassified']) for s in sections.values()),
                'entries':[sections[name] for name in entries]}
        with out.open('x') as f: json.dump(output,f,sort_keys=True,indent=2);f.write('\n')
        try:
            unchanged=all(digest(Path(name))==value for name,value in before.items())
        except OSError:
            out.unlink()
            raise
        if not unchanged:
            out.unlink()
            raise ValueError('input changed during output')
        return 0
    except (OSError,ValueError,UnicodeError) as exc:
        print('SASS_INVENTORY_FAILED:',exc,file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
