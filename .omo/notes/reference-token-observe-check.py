"""Local static/fixture checks only; no GDB, GPU, or scorer launch."""
import ast
import hashlib
from pathlib import Path
import struct
import subprocess

root = Path(__file__).resolve().parent
source = root / 'reference-token-observe.py'
tree = ast.parse(source.read_bytes(), filename=str(source))
compile(tree, str(source), 'exec')
print('PASS Python syntax compile (no gdb import executed)')
subprocess.run(['bash', '-n', str(root / 'reference-token-observe.sh')], check=True)
print('PASS bash -n')
namespace = {'struct': struct}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in {'pointer', 'vector_bytes'}:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)

class Inferior:
    def __init__(self, bounds):
        self.bounds = bounds
        self.reads = []

    def read_memory(self, address, length):
        self.reads.append((address, length))
        if (address, length) == (0x1000, 24):
            return struct.pack('<QQQ', *self.bounds)
        if (address, length) == (0x2000, 12):
            return struct.pack('<III', 7, 42, 4294967295)
        raise AssertionError('unexpected memory read')

inferior = Inferior((0x2000, 0x200c, 0x2010))
raw, bounds = namespace['vector_bytes'](inferior, 0x1000, 8)
assert struct.unpack('<III', raw) == (7, 42, 4294967295)
assert hashlib.sha256(raw).hexdigest() == hashlib.sha256(struct.pack('<III', 7, 42, 4294967295)).hexdigest()
print('PASS LE-u32 vector fixture and raw hash')
for name, bounds, limit in [
    ('reversed', (0x200c, 0x2000, 0x2010), 8),
    ('misaligned', (0x2001, 0x200d, 0x2011), 8),
    ('null', (0, 12, 16), 8),
    ('oversized-size', (0x2000, 0x200c, 0x2010), 2),
    ('oversized-capacity', (0x2000, 0x200c, 0x3000), 8),
]:
    inferior = Inferior(bounds)
    try:
        namespace['vector_bytes'](inferior, 0x1000, limit)
    except ValueError:
        assert inferior.reads == [(0x1000, 24)]
        print('PASS reject %s before token memory read' % name)
    else:
        raise AssertionError('accepted ' + name)
print('LIVE_GDB_NOT_RUN: parent-only x86_64 Linux GPU execution required')
