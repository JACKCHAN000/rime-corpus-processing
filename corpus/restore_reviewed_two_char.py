"""Restore reviewed two-character entries using existing boundary counts.

Run after frequency counting. The review is an explicit exception list, not a
tokenizer lexicon: it cannot change segmentation or inflate substring frequency.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    args = p.parse_args()
    root = args.directory
    review = json.loads(args.review.read_text(encoding='utf-8'))
    restore = {r['term']: r for r in review['restore']}
    if len(restore) != len(review['restore']):
        raise ValueError('duplicate restoration terms')
    if '新成' in restore or any(len(t) != 2 for t in restore):
        raise ValueError('only two-character terms may be restored; 新成 remains denied')
    with (root / 'base.dict.audit.tsv').open(encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        fields = reader.fieldnames
        audit_rows = list(reader)
    audit = {row['term']: row for row in audit_rows}
    original = (root / 'base.original.dict.yaml').read_text(encoding='utf-8').splitlines()
    start = original.index('...') + 1
    restored = []
    for term, decision in restore.items():
        row = audit[term]
        if row['reason'] not in ('boundary_fragment', 'no_valid_span', 'reviewed_keep'):
            raise ValueError(f'{term}: not a rejected/reviewed entry')
        if decision['confidence'] not in ('high', 'medium') or not decision['reason'].strip():
            raise ValueError(f'{term}: missing review rationale')
        weight = max(1, int(row['span_count']))
        restored.append(dict(term=term, raw_count=row['raw_count'], span_count=row['span_count'],
                             weight=weight, weight_source='span_count' if int(row['span_count']) else 'retention_floor',
                             confidence=decision['confidence'], reason=decision['reason']))
        row['weight'] = str(weight)
        row['reason'] = 'reviewed_keep'
    output = original[:start]
    removed = []
    restored_code_rows = 0
    for line in original[start:]:
        if not line or line.startswith('#'):
            output.append(line)
            continue
        term, code, old = line.split('\t')
        weight = int(audit.get(term, {}).get('weight', 0))
        if weight:
            output.append(f'{term}\t{code}\t{weight}')
            restored_code_rows += term in restore
        else:
            removed.append(f'{term}\t{code}\t{old}\t0')
    # Snapshot the previous deliverables once, without replacing existing backups.
    backup = root / 'before-two-char-review'
    backup.mkdir(exist_ok=True)
    for name in ('base.dict.yaml', 'base.dict.audit.tsv', 'base.removed.tsv', 'fragment-removals.tsv', 'validation.json'):
        source = root / name
        if source.is_file() and not (backup / name).exists():
            shutil.copy2(source, backup / name)
    if args.review.resolve() != (root / 'two-char-review.json').resolve():
        (root / 'two-char-review.json').write_text(
            json.dumps(review, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending = root / 'base.dict.audit.tsv.partial'
    with pending.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit_rows)
    pending.replace(root / 'base.dict.audit.tsv')
    for name, lines in [('base.dict.yaml', output), ('base.removed.tsv', removed)]:
        pending = root / (name + '.partial')
        pending.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        pending.replace(root / name)
    with (root / 'two-char-restored.tsv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=(
            'term', 'raw_count', 'span_count', 'weight', 'weight_source', 'confidence', 'reason'))
        writer.writeheader()
        writer.writerows(restored)
    print(json.dumps(dict(restored_terms=len(restore), restored_code_rows=restored_code_rows,
                          retention_floor_terms=sum(r['weight_source']=='retention_floor' for r in restored))))


if __name__ == '__main__':
    main()
