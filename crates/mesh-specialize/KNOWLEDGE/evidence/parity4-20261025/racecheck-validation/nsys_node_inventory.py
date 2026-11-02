#!/usr/bin/env python3
"""Read-only Nsight kernel inventory; timestamp order is not a sanitizer ordinal."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

KERNEL = 'CUPTI_ACTIVITY_KIND_KERNEL'
FIELDS = ('start', 'end', 'deviceId', 'contextId', 'streamId', 'globalPid',
          'correlationId', 'gridId', 'graphNodeId', 'shortName', 'demangledName',
          'gridX', 'gridY', 'gridZ', 'blockX', 'blockY', 'blockZ')
DIMENSIONS = ('gridX', 'gridY', 'gridZ', 'blockX', 'blockY', 'blockZ')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    p = Path(value)
    require(p.is_absolute() and str(p) == str(value) and '..' not in p.parts and
            p.resolve() == p, 'canonical absolute path required')
    return p


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def binding(path):
    require(path.is_file() and not path.is_symlink(), 'missing regular SQLite input')
    s = path.stat()
    return dict(path=str(path), sha256=digest(path), size=s.st_size,
                device=s.st_dev, inode=s.st_ino, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def no_sidecars(path):
    # This boundary accepts a closed exported database, not an active WAL reader.
    for suffix in ('-wal', '-shm', '-journal'):
        p = Path(str(path) + suffix)
        require(not p.exists() and not p.is_symlink(), 'SQLite sidecar present: ' + suffix)


def json_value(value):
    if isinstance(value, bytes):
        return {'sqlite_blob_hex': value.hex()}
    return value


def inventory(value):
    path = canonical(value)
    no_sidecars(path)
    before = binding(path)
    # immutable is deliberately NOT used: mode=ro plus query_only retains SQLite
    # integrity checks while pre/post bindings require an unchanged closed export.
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        require(db.execute('PRAGMA query_only').fetchone() == (1,), 'read-only guard')
        require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'SQLite integrity check')
        db.execute('BEGIN')
        tables = db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        schema = {}
        for name, ddl in tables:
            columns = db.execute('PRAGMA table_info(' + quote(name) + ')').fetchall()
            schema[name] = dict(ddl=ddl, columns=[dict(cid=r[0], name=r[1], type=r[2],
                not_null=bool(r[3]), default=r[4], primary_key=r[5]) for r in columns])
        require(KERNEL in schema and 'StringIds' in schema, 'required kernel/StringIds table missing')
        columns = {r['name'] for r in schema[KERNEL]['columns']}
        require(set(FIELDS) <= columns and '_rowid_' not in columns, 'unsupported kernel column schema')
        require({'id', 'value'} <= {r['name'] for r in schema['StringIds']['columns']}, 'unsupported StringIds schema')
        names = {}
        for key, text in db.execute('SELECT id,value FROM StringIds'):
            require(type(key) is int and key >= 0 and key not in names and
                    type(text) is str, 'invalid/duplicate StringIds identity')
            names[key] = text
        fields = (*FIELDS, 'graphId') if 'graphId' in columns else FIELDS
        selected = ','.join('k.' + quote(n) for n in fields)
        sql = ('SELECT k._rowid_,' + selected + ',s.value,d.value FROM ' + quote(KERNEL) +
               ' k LEFT JOIN StringIds s ON s.id=k.shortName LEFT JOIN StringIds d ON d.id=k.demangledName '
               'ORDER BY k.start,k.end,k.gridId,k._rowid_')
        records = []
        seen = set()
        for row in db.execute(sql):
            row_id = row[0]
            require(type(row_id) is int and row_id not in seen, 'kernel row identity/join multiplicity')
            seen.add(row_id)
            record = dict(zip(fields, row[1:1 + len(fields)]))
            for name, n in record.items():
                nullable = name in ('globalPid', 'correlationId', 'graphNodeId', 'graphId')
                require(n is None and nullable or type(n) is int and n >= 0, 'invalid kernel integer: ' + name)
            require(record['end'] >= record['start'], 'negative kernel duration')
            require(all(record[n] > 0 for n in DIMENSIONS), 'nonpositive launch dimension')
            short, demangled = row[-2:]
            require(type(short) is str and bool(short.strip()) and
                    type(demangled) is str and bool(demangled.strip()) and
                    short == names.get(record['shortName']) and demangled == names.get(record['demangledName']),
                    'missing or ambiguous kernel name')
            record.update(row_id=row_id, short_name=short, demangled_name=demangled)
            record.setdefault('graphId', None)
            records.append(record)
        require(records and len(records) == db.execute('SELECT count(*) FROM ' + quote(KERNEL)).fetchone()[0], 'empty/lost kernel rows')
        graphs = {}
        for name in schema:
            if 'GRAPH' not in name.upper():
                continue
            cursor = db.execute('SELECT * FROM ' + quote(name) + ' LIMIT 31')
            sample = cursor.fetchall()
            graphs[name] = dict(columns=[c[0] for c in cursor.description],
                rows=[[json_value(v) for v in row] for row in sample[:30]],
                truncated=len(sample) > 30, sample_order='unspecified database order',
                complete_graph_expansion_claim=False)
        db.rollback()
    no_sidecars(path)
    require(binding(path) == before, 'SQLite input changed during inventory')
    return dict(schema='nsys-node-inventory-v1', database=before, table_schemas=schema,
        ordering='timestamp order by start,end,gridId,rowid; NOT sanitizer global ordinal',
        kernels=records, graph_table_samples=graphs, independently_reviewed=False,
        native_qualification=False, graph_expansion_proven=False,
        limitations=['no runtime correlation join or cross-process launch alignment',
                     'graph table samples are bounded; graph replay expansion is not proven',
                     'no sanitizer ordinal, shared-symbol classification or coverage approval'])


def main(argv):
    if len(argv) != 3:
        return 2
    try:
        source, output = canonical(argv[1]), canonical(argv[2])
        require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), 'new output required')
        require(output != source and str(output) not in {str(source) + s for s in ('-wal', '-shm', '-journal')}, 'output overlaps database')
        result = inventory(source)
        with output.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
        return 0
    except (ValueError, OSError, sqlite3.Error, TypeError) as exc:
        print('Nsight inventory rejected: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
