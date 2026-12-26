"""Small checks for model/: no corpus, librime or network needed."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'model'


def run(script, *args):
    subprocess.run([sys.executable, str(MODEL / script), *map(str, args)], check=True, capture_output=True)


def table(path):
    return dict(l.split('\t') for l in path.read_text(encoding='utf-8').splitlines())


class ModelToolTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def write(self, name, text):
        p = self.tmp / name
        p.write_text(text, encoding='utf-8')
        return p

    def test_mix_normalises_each_corpus_by_its_size(self):
        base = self.write('base.txt', '我哋\t1\n我們\t1\n')
        yue, zh = self.write('yue.freq', '我哋\tx\t10\n'), self.write('zh.freq', '我們\tx\t20\n')
        run('mix.py', 'essay', '--base', base, '--yue', yue, '--zh', zh, '--yue-chars', 1000, '--zh-chars', 2000,
            '--lam', 0.5, '--out', self.tmp / 'out.txt')
        out = table(self.tmp / 'out.txt')
        self.assertEqual(out['我哋'], out['我們'])

    def test_essay_fills_missing_words_and_keeps_zero_counts(self):
        essay = self.write('essay.txt', '我\t1000\n哋\t500\n香\t300\n港\t300\n香港\t200\n犬馬之命\t0\n')
        gram = self.write('g.tsv', '我哋\t138986\n')
        (self.tmp / 'dicts').mkdir()
        self.write('dicts/cantonese.dict.yaml', '---\nname: cantonese\n...\n我哋\n')
        run('build_essay.py', '--essay', essay, '--gram-tsv', gram, '--dict-dir', self.tmp / 'dicts',
            '--out', self.tmp / 'out.txt')
        out = table(self.tmp / 'out.txt')
        self.assertGreater(int(out['我哋']), 0)
        self.assertEqual(out['犬馬之命'], '0')
        self.assertEqual(int(out['香港']), 1200)

    @unittest.skipIf(sys.platform == 'win32', 'needs GNU sort and awk')
    def test_glyphs_are_replaced_or_copied_without_duplicates(self):
        base = self.write('base.tsv', '因爲\t50000\n這裏\t40000\n這裡\t30000\n')
        essay = self.write('essay.txt', '為\t100\n裡\t100\n裏\t10\n')
        run('normalize_glyphs.py', '--base-tsv', base, '--essay', essay, '--out', self.tmp / 'o.tsv', '--sort-mem', '10M')
        self.assertEqual(table(self.tmp / 'o.tsv'), {'因為': '50000', '這裏': '40000', '這裡': '40000'})
        self.assertEqual(len((self.tmp / 'o.tsv').read_text(encoding='utf-8').splitlines()), 3)

    def test_eval_sets_do_not_overlap(self):
        sets = {k: v for k, v in json.loads((MODEL / 'eval/eval_sets.json').read_text(encoding='utf-8')).items() if k != 'note'}
        everything = [s for v in sets.values() for s in v]
        self.assertEqual(len(everything), len(set(everything)))


if __name__ == '__main__':
    unittest.main()
