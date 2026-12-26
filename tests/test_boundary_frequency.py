"""Integration checks for the release executable; no external corpus required."""
import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / 'frequency/target/release' / ('rime-frequency.exe' if os.name == 'nt' else 'rime-frequency')


class BoundaryFrequencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'work').mkdir(exist_ok=True)

    def run_case(self, text, threads=8, extra=()):
        with tempfile.TemporaryDirectory(dir=ROOT / 'work') as name:
            tmp = Path(name)
            corpus = tmp / 'corpus.txt'
            corpus.write_text(text, encoding='utf-8')
            source = tmp / 'source.yaml'
            source.write_text('---\nname: test\nsort: by_weight\n...\n'
                              '速成\tylis\t9\n速成\tabcd\t8\n新成\tylis\t100\n'
                              '速成輸入法\tabcd\t1\n香港\thk\t1\n', encoding='utf-8')
            cmd = [str(EXE), '--corpus', str(corpus), '--source', str(source),
                   '--output', str(tmp / 'out.yaml'), '--filtered-output', str(tmp / 'removed.tsv'),
                   '--tokenizer-dict', str(ROOT / 'data/segmentation/dict.txt.big'),
                   '--user-dict', str(ROOT / 'data/segmentation/cantonese.txt'),
                   '--denylist', str(ROOT / 'data/segmentation/denylist.txt'),
                   '--threads', str(threads), *extra]
            run = subprocess.run(cmd, capture_output=True)
            if extra:
                return run
            self.assertEqual(run.returncode, 0, run.stderr.decode(errors='replace'))
            with (tmp / 'out.audit.tsv').open(encoding='utf-8') as f:
                audit = {row['term']: row for row in csv.DictReader(f, delimiter='\t')}
            output = (tmp / 'out.yaml').read_text(encoding='utf-8')
            for row in audit.values():
                self.assertEqual(int(row['raw_count']), int(row['span_count']) + int(row['rejected_count']))
                self.assertLessEqual(int(row['token_count']), int(row['span_count']))
            return output, audit

    def test_threads_duplicate_codes_and_boundaries(self):
        text = '𠮷🙂香港香港\n新成員\n快速成長\n我使用速成輸入法\n速成\n'
        one = self.run_case(text, 1)
        many = self.run_case(text, 8)
        self.assertEqual(one, many)
        output, audit = one
        self.assertIn('速成\tylis\t2', output)
        self.assertIn('速成\tabcd\t2', output)
        self.assertNotIn('新成\t', output)
        self.assertEqual(audit['速成']['raw_count'], '3')
        self.assertEqual(audit['香港']['span_count'], '2')

    def test_empty_and_tiny_inputs(self):
        for text in ('', 'a', '速\n成', '速🙂成'):
            output, audit = self.run_case(text)
            self.assertEqual(audit['速成']['raw_count'], '0')
            self.assertNotIn('速成\t', output)

    def test_cannot_restore_rejected_fragments(self):
        result = self.run_case('新成員', extra=['--keep-filtered'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'would restore rejected fragments', result.stderr)


if __name__ == '__main__':
    unittest.main()
