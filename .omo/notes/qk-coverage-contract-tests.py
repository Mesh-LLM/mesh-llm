#!/usr/bin/env python3
"""CPU-only checks of the QK launch-inventory parser, not device safety."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('attention-qk-device-gates.sh')
NAMES = (
    'attention_prompt_fp8_mma_v2_k_rotated',
    'attention_prompt_fp8_mma_v3_k_rotated',
    'attention_prompt_fp8_mma_v3_k_rotated_vio',
)
PARSER = SCRIPT.read_text().rsplit("python3 - \"$OUT\" <<'PY'\n", 1)[1].split('\nPY\n', 1)[0]


class CoverageContract(unittest.TestCase):
    def test_dump_accounting_and_diagnostic_rejections(self):
        cases = (
            ('dump-counted', '3', 4, '', NAMES, True),
            ('clean-counted', '0', 0, '', NAMES, True),
            ('bad-accounting', '3', 5, '', NAMES, False),
            ('bad-status', '1', 4, '', NAMES, False),
            ('zero-status-errors', '0', 4, '', NAMES, False),
            ('invalid-access', '3', 4, '========= Invalid __shared__ write\n', NAMES, False),
            ('missing-producer', '3', 3, '', NAMES[:2], False),
            ('unexpected-producer', '3', 5, '', (*NAMES, 'unrelated'), False),
        )
        with tempfile.TemporaryDirectory(prefix='qk-coverage-contract-') as temporary:
            for name, rc, errors, diagnostic, symbols, expected in cases:
                with self.subTest(name=name):
                    root = Path(temporary) / name
                    root.mkdir()
                    launches = ''.join(
                        f'========= Launch #{i}\n=========   Kernel: {symbol}\n'
                        for i, symbol in enumerate(symbols)
                    )
                    launches += (
                        f'========= Launch #{len(symbols)} (filtered)\n'
                        '=========   Kernel: ignored\n'
                    )
                    (root / 'coverage.sanitizer.log').write_text(
                        diagnostic + launches + f'========= ERROR SUMMARY: {errors} errors\n'
                    )
                    (root / 'coverage.exit-code').write_text(rc + '\n')
                    result = subprocess.run(
                        [sys.executable, '-c', PARSER, str(root)],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                    self.assertEqual(result.returncode == 0, expected, result.stderr)
                    if expected:
                        report = json.loads((root / 'coverage.json.summary').read_text())
                        self.assertFalse(report['per_module_instrumentation_verified'])
                        self.assertEqual(report['launch_records'], 4)
                        self.assertEqual(report['symbol_counts'], dict.fromkeys(NAMES, 1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
