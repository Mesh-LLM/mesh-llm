import importlib.util
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('inventory',Path(__file__).with_name('sass_shared_inventory.py'))
inventory=importlib.util.module_from_spec(spec);spec.loader.exec_module(inventory)


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.sass=self.root/'fixture.sass';self.ptx=self.root/'fixture.ptx'
        self.text=('\t.section .text.kernel,"ax",@progbits\n'
                   ' .size kernel,(.L_end - kernel)\n'
                   'kernel:\n.text.kernel:\n'
                   ' /*0000*/ @!P0 LDS.64 R2, [R4] ;\n'
                   ' /*0010*/ UTMALDG.2D [UR4], [UR10] ;\n'
                   ' .size $local,(.L_end - $local)\n'
                   '$local:\n /*0020*/ EXIT ;\n.L_end:\n')
        self.sass.write_text(self.text);self.ptx.write_text('.visible .entry kernel(\n)\n')

    def test_actual_format_and_local_function(self):
        sections=inventory.parse_sass(self.sass);entry=sections['kernel']
        self.assertEqual(inventory.parse_ptx(self.ptx),['kernel'])
        self.assertEqual([x['symbol'] for x in entry['functions']],['kernel','$local'])
        self.assertEqual(entry['shared_accesses'][0]['predicate'],'@!P0')
        self.assertEqual(entry['shared_accesses'][0]['pc'],'0x0')
        self.assertEqual(entry['unknown_unclassified'][0]['mnemonic'],'UTMALDG.2D')

    def test_reject_truncated_duplicate_empty_and_malformed(self):
        for name,text in [('truncated',self.text.replace('.L_end:\n','')),
                          ('partial-line',self.text.rstrip('\n')),
                          ('duplicate-section',self.text+self.text),
                          ('empty-function',self.text.replace(' /*0020*/ EXIT ;\n','')),
                          ('malformed-instruction',self.text.replace(' /*0020*/ EXIT ;',' /*0020*/ EXIT')),
                          ('duplicate-function',self.text.replace('$local,(.L_end - $local)','$local,(.L_end - $local)')+self.text)]:
            with self.subTest(name=name):
                self.sass.write_text(text)
                with self.assertRaises(ValueError):inventory.parse_sass(self.sass)

    def test_reject_duplicate_ptx_entries(self):
        self.ptx.write_text('.entry kernel(\n.entry kernel(\n')
        with self.assertRaises(ValueError):inventory.parse_ptx(self.ptx)


if __name__=='__main__':unittest.main()
