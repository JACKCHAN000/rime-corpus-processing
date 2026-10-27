"""Reproducible occurrence-level reservoir samples for manual diagnostics."""
import argparse
import json
import random
import re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--corpus', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--samples', type=int, default=40)
a = p.parse_args()
terms = ['新成', '速成']
randoms = {term: random.Random(20261027 + i) for i, term in enumerate(terms)}
samples = {term: [] for term in terms}
counts = dict.fromkeys(terms, 0)
pattern = re.compile('|'.join(map(re.escape, terms)))
with a.corpus.open(encoding='utf-8') as corpus:
    for line_id, line in enumerate(corpus, 1):
        for match in pattern.finditer(line):
            term = match.group()
            counts[term] += 1
            row = dict(term=term, line=line_id, character_offset=match.start(),
                       before=line[max(0,match.start()-30):match.start()],
                       after=line[match.end():match.end()+30].rstrip())
            if len(samples[term]) < a.samples:
                samples[term].append(row)
            else:
                choice = randoms[term].randrange(counts[term])
                if choice < a.samples:
                    samples[term][choice] = row
a.output.write_text(json.dumps(dict(seed=20261027, counts=counts, samples=samples),
                               ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(counts, ensure_ascii=False))
