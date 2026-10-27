"""Reproduce the supplementary segmentation lexicon from an independent Rime source."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--base', type=Path, default=Path(__file__).with_name('dict.txt.big'))
p.add_argument('--output', type=Path, default=Path(__file__).with_name('cantonese.txt'))
a = p.parse_args()
known = {line.split()[0] for line in a.base.read_text(encoding='utf-8').splitlines() if line.strip()}
words = set()
body = False
for line in a.source.read_text(encoding='utf-8').splitlines():
    if line == '...':
        body = True
        continue
    if not body or '\t' not in line or line.startswith('#'):
        continue
    word = line.split('\t')[0]
    if 2 <= len(word) <= 4 and word not in known and word != '新成':
        words.add(word)
with a.output.open('w', encoding='utf-8', newline='\n') as f:
    for word in sorted(words - {'成屋'}):
        f.write(f'{word} 50\n')
    # Preserve the captured resource's final Windows line ending for byte-for-byte reproduction.
    f.write('成屋 100\r\n')
print(f'{len(words - {"成屋"}) + 1} entries written')
