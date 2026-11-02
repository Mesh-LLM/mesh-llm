#!/usr/bin/env python3
"""CPU fixtures for unapplied runner patch; writes temporary copies only."""
import json
import pathlib
import subprocess
import sys
import tempfile
root = pathlib.Path(__file__).resolve().parents[2]
lines = (root/'.omo/notes/sliced-sanitizer-verdict-coverage.apply_patch').read_text().splitlines(keepends=True)
updated = {}
i = 1
if sys.argv[1:] == ['--applied']:
    updated = {name: (root / name).read_text() for name in (
        '.omo/notes/attention-sliced-qualify.sh',
        '.omo/notes/gdn-sliced-sanitizers.sh')}
    i = len(lines) - 1
elif sys.argv[1:]:
    raise SystemExit('usage: sliced-sanitizer-coverage-fixtures.py [--applied]')
while i < len(lines)-1:
    kind, name = lines[i].rstrip('\n').split(': ',1)
    i += 1
    if kind == '*** Delete File':
        continue
    if kind == '*** Add File':
        body = []
        while not lines[i].startswith('*** '):
            assert lines[i].startswith('+')
            body.append(lines[i][1:]); i += 1
        updated[name] = ''.join(body)
        continue
    assert kind == '*** Update File'
    source = (root/name).read_text().splitlines(keepends=True)
    cursor = 0
    result = []
    while not lines[i].startswith('*** '):
        assert lines[i] == '@@\n'
        i += 1
        old, new = [], []
        while not lines[i].startswith(('@@','*** ')):
            mark, value = lines[i][0], lines[i][1:]
            assert mark in ' +-'
            if mark != '+': old.append(value)
            if mark != '-': new.append(value)
            i += 1
        # apply_patch selects the first matching context after the preceding hunk.
        matches = [j for j in range(cursor,len(source)-len(old)+1) if source[j:j+len(old)] == old]
        assert matches, name
        at = matches[0]
        result.extend(source[cursor:at]); result.extend(new); cursor = at+len(old)
    result.extend(source[cursor:]); updated[name] = ''.join(result)
kernel = 'fp8_a16_sliced_t16_w4s1'
def extract(source, marker):
    assert source.count(marker) == 1
    body = source.split(marker,1)[1].split('\nPY\n',1)[0]
    compile(body,'<parser>','exec')
    return body
parsers = {
 'attention': extract(updated['.omo/notes/attention-sliced-qualify.sh'], '                    python3 - "$OUT" "$fused" "$rows" "$check" "$KERNEL" <<\'PY\'\n'),
 'gdn': extract(updated['.omo/notes/gdn-sliced-sanitizers.sh'], '        python3 - "$OUT" "$rows" "$check" "$KERNEL" <<\'PY\'\n')}
def dump(count):
    text = ''.join(f'========= Launch #{i}\n=========   Kernel: {kernel}\n' for i in range(count))
    return text+f'========= Launch #{count} (filtered)\n=========   Kernel: {kernel}\n========= Launch #{count+1}\n=========   Kernel: unrelated_kernel\n========= ERROR SUMMARY: {count+2} errors\n'
passed = 0
with tempfile.TemporaryDirectory(prefix='sliced-san-fixtures-') as temporary:
    temp = pathlib.Path(temporary)
    for name, text in updated.items():
        path = temp/pathlib.Path(name).name; path.write_text(text)
        subprocess.run(['bash','-n',str(path)],check=True)
        subprocess.run(['shellcheck',str(path)],check=True)
    def case(kind,tool='memcheck',rows=9,fused='on',counts=(1,2),mutation=None,accept=True):
        global passed
        out = temp/f'case{passed}'; out.mkdir()
        labels = [(f'fused-{fused}-r{rows}-{tool}-{arm}',n) for arm,n in zip(('off','on'),counts)] if kind=='attention' else [(f'{rows}-{tool}',2)]
        summary = '========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n' if tool=='racecheck' else '========= ERROR SUMMARY: 0 errors\n'
        for label,n in labels:
            cov = label+'-coverage' if kind=='attention' else f'{rows}-coverage'
            report = {'completed':True,
                      'execution':{'stream_forward':{'fp8_prefill_sliced':{'selected':{kernel:n}}}},
                      'benchmark_selectors':{'fixture':'same'}, 'prompt_token_ids':list(range(rows)),
                      'configured_capacity':40960, 'fixed_output_tokens':4,
                      'executable_sha256':'1'*64, 'ptx_sha256':'2'*64, 'device':{'uuid':'fixture'}}
            for stem,rc,text in [(label,'0',summary),(cov,'3',dump(n))]:
                (out/f'{stem}.exit-code').write_text(rc+'\n')
                (out/f'{stem}.sanitizer.log').write_text(text)
                (out/f'{stem}.json').write_text(json.dumps(report))
        label, n = labels[-1]
        cov = label+'-coverage' if kind=='attention' else f'{rows}-coverage'
        report = json.loads((out/f'{label}.json').read_text())
        log = out/f'{label}.sanitizer.log'; clog = out/f'{cov}.sanitizer.log'
        if mutation=='verdict_rc3': (out/f'{label}.exit-code').write_text('3\n')
        if mutation=='verdict_invalid': log.write_text('========= Invalid __global__ read\n'+summary)
        if mutation=='verdict_dump': log.write_text('========= Launch #0\n'+summary)
        if mutation=='bad_summary': log.write_text('========= ERROR SUMMARY: 1 errors\n')
        if mutation=='race_warning': log.write_text('========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 1 warnings)\n')
        if mutation=='coverage_invalid': clog.write_text('========= Invalid __shared__ write\n'+clog.read_text())
        if mutation=='coverage_accounting': clog.write_text(dump(n).replace(f'{n+2} errors',f'{n+3} errors'))
        if mutation=='coverage_rc1': (out/f'{cov}.exit-code').write_text('1\n')
        if mutation=='coverage_rc0_nonzero': (out/f'{cov}.exit-code').write_text('0\n')
        if mutation=='coverage_missing': clog.write_text('========= ERROR SUMMARY: 0 errors\n')
        if mutation=='dispatch_zero':
            report['execution']['stream_forward']['fp8_prefill_sliced']['selected'][kernel]=0
            (out/f'{label}.json').write_text(json.dumps(report))
        if mutation=='dispatch_mismatch': (out/f'{cov}.json').write_text(json.dumps({'completed':True,'execution':{}}))
        if mutation=='capture_counters':
            report['execution']['stream_forward']['decode_graph']={'captures':99}
            (out/f'{cov}.json').write_text(json.dumps(report))
        if mutation=='input_mismatch':
            report['prompt_token_ids']=[999]
            (out/f'{cov}.json').write_text(json.dumps(report))
        if mutation=='incomplete': (out/f'{label}.json').write_text(json.dumps({'completed':False}))
        args = [str(out),fused,str(rows),tool,kernel] if kind=='attention' else [str(out),str(rows),tool,kernel]
        run = subprocess.run([sys.executable,'-c',parsers[kind],*args],capture_output=True,text=True,timeout=5)
        assert (run.returncode==0)==accept, (kind,tool,rows,mutation,accept,run.stderr)
        passed += 1
        print(f'PASS {passed} {kind} {tool} rows={rows} mutation={mutation} accepted={accept}')
    mutants = ['verdict_rc3','verdict_invalid','verdict_dump','bad_summary','coverage_invalid','coverage_accounting','coverage_rc1','coverage_rc0_nonzero','coverage_missing','dispatch_zero','dispatch_mismatch','incomplete']
    for tool in ('memcheck','synccheck','racecheck'):
        for rows in (9,10,11):
            case('attention',tool,rows)
            case('attention',tool,rows,fused='off',counts=(2,2))
        for mutation in mutants: case('attention',tool,mutation=mutation,accept=False)
        case('attention',tool,counts=(2,2),accept=False)
        case('attention',tool,fused='off',accept=False)
        for rows in (6,7,8,9,10): case('gdn',tool,rows)
        for mutation in mutants: case('gdn',tool,mutation=mutation,accept=False)
    for rows in (8,12):
        for fused in ('off','on'):
            case('attention',rows=rows,fused=fused,counts=(0,0))
            case('attention',rows=rows,fused=fused,accept=False)
    for kind in parsers: case(kind,'racecheck',mutation='race_warning',accept=False)
    for kind in parsers:
        case(kind, mutation='capture_counters')
        case(kind, mutation='input_mismatch', accept=False)
print(f'SLICED_SANITIZER_FIXTURES_PASS cases={passed}; syntax/ShellCheck passed; temporary scripts only')
