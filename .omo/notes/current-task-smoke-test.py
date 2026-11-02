#!/usr/bin/env python3
"""Offline fixtures exercise the collector's embedded parsers, not a GPU run."""
import ast
import hashlib
import json
import os
import pathlib
import struct
import tempfile
from typing import Callable, cast

script = pathlib.Path(__file__).with_name('current-task-smoke.sh')
source = script.read_text().split("python3 - <<'PY' > \"$OUT/collector.log\" 2>&1\n", 1)[1].rsplit('\nPY\n', 1)[0]
tree = ast.parse(source)
nodes: list[ast.stmt] = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name in {'require', 'pairs', 'load', 'embedded_hash', 'answer_ids_from_vocab', 'frozen_env'}]
namespace: dict[str, object] = {'hashlib': hashlib, 'json': json, 'os': os, 'struct': struct}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), 'exec'), namespace)
load = cast(Callable[[pathlib.Path], object], namespace['load'])
embedded_hash = cast(Callable[[pathlib.Path], str], namespace['embedded_hash'])
frozen_env = cast(Callable[[object, str, pathlib.Path], dict[str, str]], namespace['frozen_env'])
answer_ids = cast(Callable[[object, object], dict[str, int]], namespace['answer_ids_from_vocab'])


def rejects(action: Callable[[], object]) -> None:
    try:
        _ = action()
    except ValueError:
        return
    raise AssertionError('invalid fixture was accepted')


with tempfile.TemporaryDirectory(prefix='task-smoke-parser-') as temp:
    root = pathlib.Path(temp)
    path = root / 'test.json'
    _ = path.write_text('{"a": 1}')
    assert load(path) == {'a': 1}
    for value in ('{"a":1,"a":2}', '{"a":NaN}', '{} {}'):
        _ = path.write_text(value)
        rejects(lambda: load(path))
    print('PASS strict JSON accepts one object and rejects duplicate, nonfinite, trailing object')

    artifact = root / 'artifact.ninfer'
    data = b'actual-tokenizer-data'
    obj = {'id': 'tok', 'kind': 'resource', 'offset': 3, 'bytes': len(data)}
    directory: dict[str, object] = {'components': {'text': {'resources': {'tokenizer.json': 'tok'}}},
                                  'objects': [obj]}

    def make(tail: bytes) -> None:
        raw = json.dumps(directory).encode()
        payload = (32 + len(raw) + 4095) // 4096 * 4096
        _ = artifact.write_bytes(b'NINFER\0\x03' + struct.pack('<Q', len(raw)) + bytes(16) + raw
                                 + bytes(payload - 32 - len(raw)) + tail)

    make(b'pad' + data + b'ignored')
    assert embedded_hash(artifact) == hashlib.sha256(data).hexdigest()
    make(b'pad' + data[:2])
    rejects(lambda: embedded_hash(artifact))
    directory['objects'] = [obj, obj]
    make(b'pad' + data)
    rejects(lambda: embedded_hash(artifact))
    print('PASS embedded tokenizer exact bytes; rejects truncation and ambiguous object')

    vocab = {'model': {'vocab': {'OK': 31, '4': 17, 'Earth': 93, 'Yes': 7}}}
    answers = {'ok': 'OK', 'digit': '4', 'planet': 'Earth', 'yes': 'Yes'}
    assert answer_ids(vocab, answers) == {'ok': 31, 'digit': 17, 'planet': 93, 'yes': 7}
    rejects(lambda: answer_ids({'model': {'vocab': {}}}, answers))
    rejects(lambda: answer_ids({'model': {'vocab': {'OK': True}}}, {'ok': 'OK'}))
    print('PASS four vocabulary answers resolve; missing and non-integer IDs reject')

    env = [['HOME', '/original/home'], ['MESH_SPECIALIZE_SPECULATION', 'off'], ['MESH_SPECIALIZE_KV_DTYPE', 'bf16'], ['TMPDIR', '/old/tmp'], ['CUDA_CACHE_PATH', '/old/cuda'], ['XDG_CACHE_HOME', '/old/cache']]
    actual = frozen_env(env, 'bf16-off', root)
    assert actual['HOME'] == '/original/home' and actual['TMPDIR'] == str(root / 'tmp')
    assert frozen_env([p if p[0] != 'MESH_SPECIALIZE_SPECULATION' else [p[0], 'mtp4'] for p in env], 'bf16-mtp4', root)['MESH_SPECIALIZE_SPECULATION'] == 'mtp4'
    rejects(lambda: frozen_env(env, 'bf16-mtp4', root))
    rejects(lambda: frozen_env(env + [env[0]], 'bf16-off', root))
    rejects(lambda: frozen_env(env[:-1], 'bf16-off', root))
    print('PASS frozen profiles preserve env, replace only cache paths, reject duplicates and mismatch')
