"""Verify and summarize a boundary rebuild against its source and audit."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def entries(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    start = lines.index('...') + 1
    rows = [tuple(line.split('\t')) for line in lines[start:] if line and not line.startswith('#')]
    assert all(len(row) == 3 and int(row[2]) >= 0 for row in rows)
    return lines[:start], rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    args = p.parse_args()
    root = args.directory
    header, source = entries(root / 'base.original.dict.yaml')
    new_header, output = entries(root / 'base.dict.yaml')
    assert header == new_header
    with (root / 'base.dict.audit.tsv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    audit = {r['term']: r for r in rows}
    assert len(audit) == len(rows)
    for row in rows:
        raw, span, token, rejected, weight = (int(row[k]) for k in
            ('raw_count', 'span_count', 'token_count', 'rejected_count', 'weight'))
        assert raw == span + rejected and 0 <= token <= span <= raw
        assert weight == (max(1, span) if row['reason'] == 'reviewed_keep'
                          else span if row['reason'] == 'kept' else 0)
    expected = [(term, code, audit[term]['weight']) for term, code, old in source
                if term in audit and int(audit[term]['weight']) > 0]
    assert output == expected, 'output rows/order/weights differ from audit'
    removed = [line.split('\t') for line in (root / 'base.removed.tsv').read_text(encoding='utf-8').splitlines()]
    assert len(output) + len(removed) == len(source)
    expected_removed = [(term, code, old, '0') for term, code, old in source
                        if term not in audit or int(audit[term]['weight']) == 0]
    assert [tuple(row) for row in removed] == expected_removed
    assert not any(term == '新成' for term, _, _ in output)
    for term in ('速成', '唔該', '唔知', '係咪', '做緊嘢', '新成員', '新成立', '啱好', '報訊'):
        assert int(audit[term]['weight']) > 0, term
    with (root / 'fragment-removals.tsv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sorted((r for r in rows if r['reason'] in ('denylist', 'boundary_fragment')),
                               key=lambda r: int(r['raw_count']), reverse=True))
    base = Path(__file__).resolve().parents[1]
    inputs = [args.corpus, root / 'base.original.dict.yaml',
              base / 'data/segmentation/dict.txt.big', base / 'data/segmentation/cantonese.txt',
              base / 'data/segmentation/denylist.txt', base / 'frequency/Cargo.lock',
              base / 'frequency/src/main.rs', base / 'frequency/src/boundary.rs']
    review_path = root / 'two-char-review.json'
    if review_path.exists():
        review = json.loads(review_path.read_text(encoding='utf-8'))
        reviewed_terms = {r['term'] for r in review['restore']}
        assert reviewed_terms == {r['term'] for r in rows if r['reason'] == 'reviewed_keep'}
        assert all(len(t) == 2 and t != '新成' for t in reviewed_terms)
        inputs.extend([review_path, base / 'corpus/restore_reviewed_two_char.py'])
    result = dict(source_rows=len(source), output_rows=len(output), removed_rows=len(removed),
                  unique_terms=len(audit), reasons=dict(collections.Counter(r['reason'] for r in rows)),
                  ylis=[row for row in output if row[1] == 'ylis'],
                  examples={term: audit[term] for term in ('新成', '速成', '啱好', '報訊', '唔該', '做緊嘢')},
                  policy=dict(tokenizer='jieba-rs 0.11.0', hmm=False, threads=8,
                              low_frequency_threshold=1, same_code_filter_threshold=1,
                              fragment_raw_min=100, fragment_span_max_exclusive=100,
                              fragment_span_ratio_max_exclusive=0.01,
                              fragment_requires_unknown_lexicon_and_zero_tokens=True,
                              reviewed_keep_weight='max(1, span_count)',
                              review_file=str(review_path) if review_path.exists() else None),
                  inputs={str(path): {'bytes': path.stat().st_size, 'sha256': digest(path)} for path in inputs},
                  output_sha256=digest(root / 'base.dict.yaml'),
                  checks='header, original codes/order, weights, count invariants, removal partition, protected phrases',
                  limits=['No Rime runtime/deployment test', 'No held-out manually labeled accuracy estimate',
                          'No source rebalancing or additional deduplication',
                          'Grammar rebuilt from cached character statistics, not recounted'])
    (root / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('source_rows','output_rows','removed_rows','reasons','ylis')},ensure_ascii=False))


if __name__ == '__main__':
    main()
