"""Synthetic SQLite boundary tests, never native qualification."""
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('node_inventory', Path(__file__).with_name('nsys_node_inventory.py'))
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)


class NodeInventoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.db = self.root / 'trace.sqlite'
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('CREATE TABLE StringIds(id INTEGER,value TEXT)')
            db.executemany('INSERT INTO StringIds VALUES (?,?)', [(1,'kernel'),(2,'kernel_demangled')])
            db.execute('CREATE TABLE ' + n.KERNEL + '(' + ','.join(k + ' INTEGER' for k in n.FIELDS) + ')')
            values = dict.fromkeys(n.FIELDS, 1)
            values.update(start=10, end=20, globalPid=None, correlationId=None, graphNodeId=None,
                          shortName=1, demangledName=2)
            db.execute('INSERT INTO ' + n.KERNEL + ' VALUES (' + ','.join('?' for _ in n.FIELDS) + ')',
                       [values[k] for k in n.FIELDS])

    def sql(self, statement, args=()):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute(statement, args)

    def test_old_schema_preserves_row_ids_and_names_without_side_effects(self):
        before = n.binding(self.db)
        result = n.inventory(self.db)
        self.assertEqual(n.binding(self.db), before)
        self.assertEqual(list(self.root.iterdir()), [self.db])
        self.assertFalse(result['native_qualification'])
        self.assertFalse(result['independently_reviewed'])
        self.assertFalse(result['graph_expansion_proven'])
        self.assertNotIn('passed', result)
        row = result['kernels'][0]
        self.assertEqual((row['row_id'],row['short_name'],row['demangled_name']), (1,'kernel','kernel_demangled'))
        self.assertIsNone(row['graphId'])
        self.assertNotIn('ordinal',row)
        self.assertIn('CREATE TABLE', result['table_schemas'][n.KERNEL]['ddl'])
        output = self.root/'nodes.json'
        self.assertEqual(n.main(['producer',str(self.db),str(output)]),0)
        self.assertEqual(json.loads(output.read_bytes())['kernels'], result['kernels'])
        self.assertEqual(n.main(['producer',str(self.db),str(output)]),1)

    def test_optional_graph_identity_and_bounded_sample(self):
        self.sql('ALTER TABLE ' + n.KERNEL + ' ADD COLUMN graphId INTEGER')
        self.sql('UPDATE ' + n.KERNEL + ' SET graphId=4,graphNodeId=7,correlationId=11')
        self.sql('CREATE TABLE CUDA_GRAPH_NODE_EVENTS(graphNodeId INTEGER, payload BLOB)')
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executemany('INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES (?,?)',[(x,b'abc') for x in range(31)])
        result = n.inventory(self.db)
        self.assertEqual(result['kernels'][0]['graphId'],4)
        graph = result['graph_table_samples']['CUDA_GRAPH_NODE_EVENTS']
        self.assertTrue(graph['truncated'])
        self.assertEqual(len(graph['rows']),30)
        self.assertEqual(graph['rows'][0][1], {'sqlite_blob_hex':'616263'})
        self.assertFalse(graph['complete_graph_expansion_claim'])
        self.sql('DELETE FROM CUDA_GRAPH_NODE_EVENTS WHERE graphNodeId=30')
        self.assertFalse(n.inventory(self.db)['graph_table_samples']['CUDA_GRAPH_NODE_EVENTS']['truncated'])

    def test_unused_empty_string_is_not_a_kernel_name(self):
        # Real historical export: StringIds id14 is empty and never referenced
        # by kernel shortName/demangledName. It is valid nonkernel string data.
        self.sql('INSERT INTO StringIds VALUES (14, "")')
        self.assertEqual(len(n.inventory(self.db)['kernels']), 1)
        for column in ('shortName', 'demangledName'):
            with self.subTest(column=column):
                saved = self.db.read_bytes()
                self.sql('UPDATE ' + n.KERNEL + ' SET ' + column + '=14')
                with self.assertRaises(ValueError): n.inventory(self.db)
                self.db.write_bytes(saved)
        self.sql('INSERT INTO StringIds VALUES (14, "unused duplicate")')
        with self.assertRaises(ValueError): n.inventory(self.db)

    def test_duplicate_or_missing_names_rejected(self):
        for statement in ('INSERT INTO StringIds VALUES (1,"duplicate")',
                          'DELETE FROM StringIds WHERE id=1', 'UPDATE StringIds SET value="" WHERE id=1'):
            with self.subTest(statement=statement):
                saved=self.db.read_bytes()
                self.sql(statement)
                with self.assertRaises(ValueError): n.inventory(self.db)
                self.db.write_bytes(saved)

    def test_invalid_time_dimensions_and_ids_rejected(self):
        for name, value in [('end',9),('start',-1),('gridX',0),('blockZ',-1),
                            ('gridY',1.5),('deviceId',None),('streamId',-1),('shortName',99)]:
            with self.subTest(name=name,value=value):
                saved=self.db.read_bytes()
                self.sql('UPDATE ' + n.KERNEL + ' SET ' + name + '=?',(value,))
                with self.assertRaises(ValueError): n.inventory(self.db)
                self.db.write_bytes(saved)

    def test_missing_table_or_column_rejected(self):
        for statement in ('DROP TABLE StringIds','DROP TABLE '+n.KERNEL,
                          'ALTER TABLE '+n.KERNEL+' RENAME COLUMN gridX TO missing'):
            with self.subTest(statement=statement):
                saved=self.db.read_bytes()
                self.sql(statement)
                with self.assertRaises(ValueError): n.inventory(self.db)
                self.db.write_bytes(saved)

    def test_sidecars_corruption_and_changed_binding_rejected(self):
        for suffix in ('-wal','-shm','-journal'):
            p=Path(str(self.db)+suffix); p.write_bytes(b'active')
            with self.assertRaises(ValueError): n.inventory(self.db)
            p.unlink()
        original=n.binding(self.db)
        with patch.object(n,'binding',side_effect=[original,dict(original,sha256='0'*64)]):
            with self.assertRaisesRegex(ValueError,'changed during inventory'): n.inventory(self.db)
        self.db.write_bytes(b'not sqlite')
        with self.assertRaises(sqlite3.Error): n.inventory(self.db)


if __name__ == '__main__':
    unittest.main()
