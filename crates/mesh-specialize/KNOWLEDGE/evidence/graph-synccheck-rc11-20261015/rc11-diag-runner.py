import datetime, hashlib, json, os, pathlib, signal, subprocess, sys, time, traceback

Y = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/qcache-20261015.WZ9pwp')
O = Y / 'rc11-diag'
UNITS = ['ninfer-qwen38.service', 'battlecity-comfy.service']
initial = {}
scopes = []
child = None
rc = 0
started = datetime.datetime.now().astimezone().isoformat()

def write(name, value):
    (O / name).write_text(json.dumps(value, indent=2) + '\n')

def call(args):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def interrupted(sig, frame):
    raise SystemExit(128 + sig)

def run(tag, mode='off', graph='auto', tool='synccheck', outputs=16, extra=(), trace=False):
    global child
    env = {k: v for k, v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
    env['PATH'] = '/usr/local/cuda/bin:' + env.get('PATH', '/usr/bin:/bin')
    env.update(CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_KV_DTYPE='bf16', MESH_SPECIALIZE_SPECULATION=mode)
    if graph == 'off':
        env.update(MESH_SPECIALIZE_DECODE_GRAPH='off', MESH_SPECIALIZE_VERIFY_GRAPH='off')
    command = [str(Y/'bundle/xtask'), 'specialize', 'qwen-model-bench', '--artifact', '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer', '--tokens', '@'+str(Y/'qcache-a/inputs/8192.txt'), '--output-tokens', str(outputs), '--repetitions', '1', '--ptx', str(Y/'bundle/probes.ptx'), '--device', '0', '--output', str(O/(tag+'.json')), '--capacity', '16384']
    if tool:
        command = ['compute-sanitizer', '--tool', tool, '--error-exitcode', '97', '--print-level', 'info', *extra, *command]
    if trace:
        command = ['strace', '-f', '-e', 'trace=process,signal', '-o', str(O/(tag+'.strace')), *command]
    scope = f'rc11-{tag}-{os.getpid()}.scope'
    scopes.append(scope)
    command = ['systemd-run', '--user', '--scope', '--unit='+scope, '-p', 'MemoryMax=48G', '-p', 'MemorySwapMax=16G', '-p', 'ManagedOOMPreference=omit', 'timeout', '--kill-after=30s', '3600', *command]
    print('RUN', tag, datetime.datetime.now().isoformat(), flush=True)
    write(tag+'.run.json', {'argv': command, 'environment': {k:v for k,v in env.items() if k.startswith('MESH_SPECIALIZE_') or k=='CUDA_VISIBLE_DEVICES'}, 'started': datetime.datetime.now().isoformat()})
    with (O/(tag+'.log')).open('w') as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        code = child.wait()
        child = None
    text = (O/(tag+'.log')).read_text()
    receipt = {'rc': code, 'summary': [l for l in text.splitlines() if 'SUMMARY:' in l], 'tail': text.splitlines()[-12:], 'bench_written': (O/(tag+'.json')).exists()}
    write(tag+'.result.json', receipt)
    print('DONE', tag, json.dumps(receipt), flush=True)
    (O/(tag+'.kernel.log')).write_text(call(['journalctl', '-k', '--since', started, '--no-pager', '-g', 'segfault|xtask|sanitizer', '-n', '40']).stdout)
    call(['systemctl', '--user', 'stop', scope])
    return code

try:
    for sig in [signal.SIGTERM, signal.SIGHUP, signal.SIGINT]:
        signal.signal(sig, interrupted)
    O.mkdir(exist_ok=False)
    (O/'.debug-journal.md').write_text('Diagnosis only. No source edits or git writes.\nArtifacts retained by request: rc11-diag/, runner, console, tmux observer.\nTemporary state: GPU0 lock, scopes, initially active user services; restored in finally.\nHypotheses: candidate bug; baseline graph/driver/sanitizer interaction; target-independent sanitizer failure.\nCompare baseline graph/eager/no sanitizer; capture child SIGSEGV and kernel DSO attribution.\n')
    write('task-exit.json', {'state':'running', 'started':started})
    write('cleanup.json', {'state':'pending', 'services_before':initial})
    for unit in UNITS:
        initial[unit] = call(['systemctl','--user','is-active',unit]).stdout.strip()
    write('services-before.json', initial)
    for unit, state in initial.items():
        if state == 'active':
            subprocess.run(['systemctl','--user','stop',unit], check=True)
    apps = call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
    (O/'gpu0-before.csv').write_text(apps.stdout)
    if apps.returncode or apps.stdout.strip():
        raise RuntimeError('GPU0 not exclusive: '+apps.stdout)
    (O/'sanitizer-version.txt').write_text(call(['/usr/local/cuda/bin/compute-sanitizer','--version']).stdout)
    (O/'kernel-before.log').write_text(call(['journalctl','-k','--since','2 hours ago','--no-pager','-g','segfault|xtask|sanitizer','-n','40']).stdout)
    auto = run('baseline-off-auto')
    run('baseline-off-eager', graph='off')
    run('baseline-mtp4-auto', mode='mtp4')
    run('baseline-control-auto', tool=None)
    if auto == 11:
        run('baseline-memcheck-auto', tool='memcheck')
        run('baseline-two-auto', outputs=2)
        run('baseline-all-auto', outputs=2, extra=['--target-processes','all'], trace=True)
except SystemExit as error:
    rc = int(error.code or 0)
except BaseException:
    rc = 2
    print(traceback.format_exc(), flush=True)
    if O.exists():
        (O/'runner-error.txt').write_text(traceback.format_exc())
finally:
    for sig in [signal.SIGTERM, signal.SIGHUP, signal.SIGINT]:
        signal.signal(sig, signal.SIG_IGN)
    if child is not None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    for scope in scopes:
        call(['systemctl','--user','stop',scope])
    restored = True
    for unit, state in initial.items():
        if state == 'active' and call(['systemctl','--user','start',unit]).returncode:
            restored = False
    health = ''
    for attempt in range(180):
        health = call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health']).stdout.strip()
        if health == '200':
            break
        time.sleep(1)
    after = {unit:call(['systemctl','--user','is-active',unit]).stdout.strip() for unit in UNITS}
    restored = restored and after == initial and health == '200'
    if not restored:
        rc = 99
    if O.exists():
        write('cleanup.json', {'restored':restored,'services_before':initial,'services_after':after,'health_http':health,'owned_processes_stopped':child is None or child.poll() is not None})
        write('task-exit.json', {'exit_code':rc,'started':started,'finished':datetime.datetime.now().astimezone().isoformat()})
    print('EXIT='+str(rc), flush=True)
sys.exit(rc)
