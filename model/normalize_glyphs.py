#!/usr/bin/env python3
"""Rewrite the base model's keys with the glyphs the Rime dictionary actually outputs.

A glyph the dictionary effectively never uses is replaced (REPLACE). Where both forms are in use a second key is added,
so either form gets the context bonus. Duplicate keys keep the highest value. Needs GNU sort and awk.
"""
import argparse, collections, os, subprocess
import opencc

REPLACE = {'爲': '為', '衆': '眾', '啓': '啟', '綫': '線'}
EXTRA_COPY = {'恆': '恒'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-tsv', required=True, help='dump_gram output of the base model')
    ap.add_argument('--essay', required=True, help='mixed essay; its single-character counts decide the common form')
    ap.add_argument('--out', required=True)
    ap.add_argument('--sort-mem', default='2G')
    a = ap.parse_args()
    hk, tw = opencc.OpenCC('t2hk'), opencc.OpenCC('t2tw')
    freq = collections.Counter()
    for l in open(a.essay, encoding='utf8'):
        p = l.rstrip('\n').split('\t')
        if len(p) > 1 and len(p[0]) == 1 and p[1].isdigit():
            freq[p[0]] = int(p[1])
    seen = set()
    for l in open(a.base_tsv, encoding='utf8'):
        seen.update(l[:l.rindex('\t')])
    copy = dict(EXTRA_COPY)
    for c in sorted(seen):
        if ord(c) < 0x3400 or c in REPLACE:
            continue
        forms = [x for x in (hk.convert(c), tw.convert(c)) if x != c and len(x) == 1 and freq[x] > freq[c]]
        if forms:
            copy[c] = max(forms, key=lambda x: freq[x])
    print('replace', REPLACE, 'copy', copy)
    rep, add, watch = str.maketrans(REPLACE), str.maketrans(copy), set(copy)
    raw = a.out + '.raw'
    with open(raw, 'w', encoding='utf8') as o:
        for l in open(a.base_tsv, encoding='utf8'):
            k, v = l.rstrip('\n').rsplit('\t', 1)
            k = k.translate(rep)
            o.write(f'{k}\t{v}\n')
            if watch & set(k):
                o.write(f'{k.translate(add)}\t{v}\n')
    env = dict(os.environ, LC_ALL='C')
    tmp = os.path.dirname(os.path.abspath(a.out))
    with open(a.out, 'wb') as o:
        s = subprocess.Popen(['sort', '-S', a.sort_mem, '-T', tmp, '-t', '\t', '-k1,1', '-k2,2nr', raw],
                             stdout=subprocess.PIPE, env=env)
        subprocess.run(['awk', '-F', '\t', '$1!=p{print;p=$1}'], stdin=s.stdout, stdout=o, env=env, check=True)
        s.stdout.close()
        if s.wait():
            raise SystemExit('sort failed')
    os.remove(raw)


if __name__ == '__main__':
    main()
