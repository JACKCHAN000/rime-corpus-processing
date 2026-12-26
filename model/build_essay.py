#!/usr/bin/env python3
"""Refine the mixed essay: overlap correction, missing Cantonese words, weight scale.

1. Deduplicate the mixed essay (mix.py essay), keeping the larger count.
2. Add missing words using counts from the 0.7-Cantonese character model (dump_gram output), rescaled to the essay:
   - the 35,000 most frequent words of cantonese.dict.yaml that have no weight anywhere;
   - free-standing 2-4 character strings absent from every dictionary (PMI >= 3, one-character extension ratio < 0.35).
3. From long to short, subtract the counts explained by longer words; damp single characters with
   c / (1 + beta * explained / c), then power 0.80, renormalised to the original single-character total.
4. Multiply multi-character words by 6 to bring them closer to the explicit weights in the dictionaries.
5. Keep zero-count words: words that exist only in the essay stop being typable when their line is removed.
"""
import argparse, glob, math, os
from collections import defaultdict

GLUE = set('的嘅了咗和與或及在喺是係把將被讓從給著着呢嗎吧呀啊啦嘛哦')
GRAM_TO_ESSAY = 0.068


def build_essay(essay, gram_tsv, dict_dir, out_path,
                beta=2.0, pow_c1=0.80, multi_scale=6.0,
                add_cant_n=35000, unified_overlap=True):
    # 1. Load and deduplicate new-essay-cantonese.txt
    e_new = {}
    with open(essay, encoding='utf8') as f:
        for l in f:
            l = l.rstrip('\r\n')
            if '\t' in l:
                w, c = l.rsplit('\t', 1)
                c = int(c)
                if w not in e_new or c > e_new[w]:
                    e_new[w] = c

    s1_orig = sum(c for w, c in e_new.items() if len(w) == 1)

    # 2. Scan cn_dicts to identify explicit-weight entries and cantonese.dict.yaml entries
    all_dict, has_wt, cant_words = set(), set(), set()
    for p in glob.glob(os.path.join(dict_dir, '*.dict.yaml')):
        name = os.path.basename(p)
        body = False
        with open(p, encoding='utf8') as f:
            for l in f:
                l = l.rstrip('\r\n')
                if l == '...':
                    body = True
                    continue
                if not body or not l or l.startswith('#'):
                    continue
                parts = l.split('\t')
                w = parts[0]
                all_dict.add(w)
                if len(parts) >= 3 and parts[2]:
                    has_wt.add(w)
                if name == 'cantonese.dict.yaml':
                    cant_words.add(w)

    # 3. Load g_yue.tsv (len 2..5) for missing cantonese words and free standalone missing words
    g_yue = {}
    with open(gram_tsv, encoding='utf8') as f:
        for l in f:
            k, v = l.rstrip('\n').rsplit('\t', 1)
            if '$' in k:
                continue
            if 2 <= len(k) <= 5:
                g_yue[k] = math.exp(int(v) / 1e4)

    cant_miss = sorted(
        ((cnt, k) for k, cnt in g_yue.items()
         if k in cant_words and k not in has_wt and k not in e_new),
        reverse=True,
    )[:add_cant_n]

    max_l, max_r = defaultdict(float), defaultdict(float)
    for k, cnt in g_yue.items():
        if len(k) >= 3:
            if k[1:] in g_yue and cnt > max_l[k[1:]]:
                max_l[k[1:]] = cnt
            if k[:-1] in g_yue and cnt > max_r[k[:-1]]:
                max_r[k[:-1]] = cnt

    p1 = {w: (c + 1) / s1_orig for w, c in e_new.items() if len(w) == 1}
    free_words = []
    for k, cnt in g_yue.items():
        if len(k) > 4 or k in all_dict or k in e_new:
            continue
        if not all(ch in p1 for ch in k):
            continue
        if k[0] in GLUE or k[-1] in GLUE:
            continue
        if max(max_l.get(k, 0.0), max_r.get(k, 0.0)) / cnt >= 0.35:
            continue
        pmi = math.log(cnt * GRAM_TO_ESSAY) - math.log(s1_orig) - sum(math.log(p1[ch]) for ch in k)
        if pmi >= 3.0 and cnt >= math.exp(8.5):
            free_words.append((cnt, k))
    free_words.sort(reverse=True)

    # 4. Top-down residual substring-overlap accounting
    vocab = dict(e_new)
    if unified_overlap:
        for cnt, k in cant_miss:
            vocab[k] = max(1, round(cnt * GRAM_TO_ESSAY))
        for cnt, k in free_words:
            vocab[k] = max(1, round(cnt * GRAM_TO_ESSAY))

    by_len = defaultdict(list)
    for w in vocab:
        by_len[len(w)].append(w)
    res = dict(vocab)
    explained = {w: 0 for w in vocab}
    for L in range(max(by_len), 1, -1):
        for w in by_len[L]:
            rw = res[w]
            if rw <= 0:
                continue
            for i in range(L):
                for j in range(i + 1, L + 1):
                    if j - i == L:
                        continue
                    sub = w[i:j]
                    if sub in explained:
                        explained[sub] += rw
                        res[sub] -= rw
        for w in by_len[L - 1]:
            if res[w] < 0:
                res[w] = 0

    # 5. Single-char overlap damping + power transform (renormalized to s1_orig)
    c1_raw = {}
    for w, c in e_new.items():
        if len(w) == 1 and c > 0:
            v = c / (1.0 + beta * explained[w] / c)
            c1_raw[w] = v ** pow_c1
    k1 = s1_orig / sum(c1_raw.values())

    out = {}
    for w, v in c1_raw.items():
        ci = int(max(1, round(v * k1)))
        out[w] = ci

    # 6. Multi-character words scaled by multi_scale, zero-count words are appended at the end
    for w, c in e_new.items():
        if len(w) > 1 and c > 0:
            out[w] = int(max(1, round(c * multi_scale)))
    for cnt, k in cant_miss:
        out[k] = int(max(1, round(cnt * GRAM_TO_ESSAY * multi_scale)))
    for cnt, k in free_words:
        out[k] = int(max(1, round(cnt * GRAM_TO_ESSAY * multi_scale)))

    with open(out_path, 'w', encoding='utf8', newline='\n') as f:
        for w in sorted(out):
            f.write(f'{w}\t{out[w]}\n')
        for w in e_new:
            if w and w not in out:
                f.write(f'{w}\t0\n')
    sz = os.path.getsize(out_path)
    print(f'WROTE {out_path}: entries={len(out)} bytes={sz} ({sz/1e6:.2f}MB) '
          f'cant_miss={len(cant_miss)} free_words={len(free_words)}', flush=True)
    return out_path, len(out), sz


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--essay', required=True, help='output of mix.py essay')
    ap.add_argument('--gram-tsv', required=True, help='dump of the 0.7-Cantonese character model')
    ap.add_argument('--dict-dir', required=True, help='cn_dicts folder of the scheme')
    ap.add_argument('--out', required=True)
    ap.add_argument('--beta', type=float, default=2.0)
    ap.add_argument('--pow-c1', type=float, default=0.80)
    ap.add_argument('--multi-scale', type=float, default=6.0)
    ap.add_argument('--add-cant', type=int, default=35000)
    ap.add_argument('--no-unified-overlap', action='store_true')
    a = ap.parse_args()
    build_essay(a.essay, a.gram_tsv, a.dict_dir, a.out, a.beta, a.pow_c1, a.multi_scale,
                a.add_cant, not a.no_unified_overlap)
