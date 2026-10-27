"""Rebuild the character model from completed shard results, without altering them.

This deliberately does not apply word-boundary filtering to character n-grams.
Cache provenance must be checked by the caller: old checkpoints record byte ranges,
not a corpus content hash. It is a rebuild of cached statistics, not a fresh count.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--reference-tsv', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--build-grammar', type=Path, required=True)
    p.add_argument('--language', default='zh-hant-cantonese')
    args = p.parse_args()
    if not args.language or any(c in args.language for c in '/\\:'):
        raise ValueError('invalid language file name')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tsv = args.output_dir / (args.language + '.2_6gram.tsv')
    if tsv.exists():
        raise FileExistsError(tsv)
    checkpoints = sorted((args.cache / 'partitions').glob('worker-*.done'))
    end = 0
    for checkpoint in checkpoints:
        fields = dict(line.split('=') for line in checkpoint.read_text().splitlines())
        if int(fields['start']) != end:
            raise ValueError('non-contiguous corpus checkpoint')
        end = int(fields['end'])
    if end != args.corpus.stat().st_size:
        raise ValueError('cached corpus size differs')
    shards = sorted((args.cache / 'shard-results').glob('shard-*.tsv'))
    if len(shards) != 512:
        raise ValueError('expected all 512 completed shards')
    rows = 0
    with tsv.with_suffix('.partial').open('wb') as out:
        for shard in shards:
            n = 0
            with shard.open('rb') as f:
                for line in f:
                    term, frequency = line.decode('utf-8').rstrip('\r\n').split('\t')
                    if not 2 <= len(term) <= 6 or int(frequency) < 1:
                        raise ValueError('invalid gram row')
                    out.write(line)
                    n += 1
            if n != int(shard.with_suffix('.done').read_text()):
                raise ValueError('shard row count differs from checkpoint')
            rows += n
    tsv.with_suffix('.partial').rename(tsv)
    digest = sha256(tsv)
    if digest != sha256(args.reference_tsv):
        raise ValueError('reconstructed statistics differ from reference export')
    print(f'Validated {rows:,} character n-grams; compiling...', flush=True)
    with tsv.open('rb') as source:
        subprocess.run([str(args.build_grammar.resolve()), args.language],
                       cwd=args.output_dir, stdin=source, check=True)
    gram = args.output_dir / (args.language + '.gram')
    if not gram.is_file() or gram.stat().st_size == 0:
        raise RuntimeError('compiler produced no model')
    report = dict(mode='recompile_existing_character_statistics', rows=rows,
                  corpus=str(args.corpus), corpus_bytes=end, cache=str(args.cache),
                  provenance_limit='Old checkpoints have no corpus hash; size and range coverage verified only.',
                  tsv_sha256=digest, gram_sha256=sha256(gram), gram_bytes=gram.stat().st_size,
                  word_fragment_filter_applied=False)
    (args.output_dir / 'grammar-build.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
