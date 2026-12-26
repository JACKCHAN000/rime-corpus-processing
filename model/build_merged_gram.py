#!/usr/bin/env python3
"""Merge the base word-bigram model with our Cantonese-heavy character n-grams, pruned to a phone-sized .gram.

Inputs are text dumps (key<TAB>int(log(value)*10000)) made by dump_gram and normalize_glyphs.py.
The algorithm is described in docs/TECHNICAL.md. Peak memory is about 5 GB.
"""
import argparse
import collections
import gc
import math
import os
import subprocess
import sys
import time


# Values chosen on the tuning sentences; "shift" is in nats and lowers base-model scores
PARAMS = dict(
    target_total=4_150_000,   # about 36 MB; 5_750_000 gives about 48 MB
    t=0.80,                   # main Cantonese share threshold
    extra_notbase_t=0.60,     # keep 0.60<=s<0.80 Cantonese keys absent from the base model
    shift_bos=1.5,            # base shift for $word
    shift_eos=4.0,            # base shift for word$
    shift_p2=6.5,             # base shift for 2-char plain keys (decouples from Cantonese p2)
    shift_p3=3.5,             # base shift for 3-char plain keys
    shift_p4=3.5,             # base shift for 4-char plain keys
    p2_score_pen=2.5,         # budget priority penalty for base 2-char keys
    bos_eos_bonus=1.0,        # budget priority bonus for base bos/eos keys
    nofrag_ratio=0.80,        # drop non-essay Cantonese keys with superstring >= 80% count
    boost_notbase=1.5,        # boost (nats) for non-eos Cantonese keys absent from the base model
)


def load_tsv(path):
    return {l[:l.rindex('\t')]: int(l[l.rindex('\t') + 1:]) for l in open(path, encoding='utf8')}


def logsumexp_int(a, b):
    if a < b:
        a, b = b, a
    d = (b - a) / 1e4
    if d < -20:
        return a
    return a + int(round(math.log1p(math.exp(d)) * 1e4))


def build_gram(base_tsv, yue_tsv, zh_tsv, essay, quick5_dict, build_grammar, out_dir, target_total=None):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    p = dict(PARAMS)
    if target_total is not None:
        p['target_total'] = int(target_total)

    essay_nz = set()
    for l in open(essay, encoding='utf8'):
        w, c = l.rstrip('\n').split('\t')
        if int(c) > 0:
            essay_nz.add(w)

    first_code = {}
    body = False
    for l in open(quick5_dict, encoding='utf8'):
        l = l.rstrip('\r\n')
        if l == '...':
            body = True
            continue
        if body and '\t' in l:
            parts = l.split('\t')
            if len(parts[0]) == 1 and parts[1].isalpha():
                first_code.setdefault(parts[0], parts[1])

    def is_typable(k):
        s = k[1:] if k.startswith('$') else (k[:-1] if k.endswith('$') else k)
        if not s or '$' in s:
            return False
        return all(ch in first_code for ch in s)

    g7 = load_tsv(yue_tsv)
    g3 = load_tsv(zh_tsv)
    sh = {}
    for k, v in g7.items():
        v7 = math.exp(v / 1e4)
        v3 = math.exp(g3[k] / 1e4) if k in g3 else 0.0
        if v3:
            a = max(0.0, (0.7 * v7 - 0.3 * v3) / 0.4)
            b = max(0.0, (0.7 * v3 - 0.3 * v7) / 0.4)
        else:
            a, b = 1.0, 0.0
        sh[k] = (v, a / (a + b) if (a + b) else 0.0)
    del g7, g3
    gc.collect()

    max_super = {}
    for k, (v, s) in sh.items():
        if '$' in k and not (k.endswith('$') and '$' not in k[:-1]):
            continue
        if len(k) >= 3:
            p1, p2 = k[:-1], k[1:]
            if v > max_super.get(p1, 0):
                max_super[p1] = v
            if v > max_super.get(p2, 0):
                max_super[p2] = v

    nf_delta = int(round(math.log(p['nofrag_ratio']) * 1e4))
    ours = {}
    for k, (v, s) in sh.items():
        if s < p['extra_notbase_t'] or len(k) > 4 or not is_typable(k):
            continue
        is_end = k.endswith('$')
        base = k[:-1] if is_end else k
        if base not in essay_nz and max_super.get(k, 0) >= v + nf_delta:
            continue
        ours[k] = (v, is_end, s < p['t'])
    del sh, max_super
    gc.collect()

    sh_bos = int(round(p['shift_bos'] * 1e4))
    sh_eos = int(round(p['shift_eos'] * 1e4))
    sh_p2 = int(round(p['shift_p2'] * 1e4))
    sh_p3 = int(round(p['shift_p3'] * 1e4))
    sh_p4 = int(round(p['shift_p4'] * 1e4))
    b_no_int = int(round(p['boost_notbase'] * 1e4))
    p2_pen = p['p2_score_pen']
    be_bon = p['bos_eos_bonus']

    def eval_base(k, v):
        L = len(k)
        if L > 4:
            return False, 0.0, 0
        if k.startswith('$'):
            vs = v - sh_bos
            sc = v / 1e4 + be_bon
        elif k.endswith('$'):
            vs = v - sh_eos
            sc = v / 1e4 + be_bon
        elif L == 2:
            vs = v - sh_p2
            sc = v / 1e4 - p2_pen
        elif L == 3:
            vs = v - sh_p3
            sc = v / 1e4
        else:
            vs = v - sh_p4
            sc = v / 1e4
        if vs <= 0:
            return False, 0.0, 0
        return True, sc, vs

    seen_in_base = set()
    hist = collections.Counter()
    n_shared_kept = 0
    for l in open(base_tsv, encoding='utf8'):
        k, v = l.rstrip('\n').rsplit('\t', 1)
        vi = int(v)
        if k in ours:
            seen_in_base.add(k)
        ok, sc, vs = eval_base(k, vi)
        if not ok:
            continue
        if k in ours and not ours[k][2]:
            n_shared_kept += 1
        else:
            hist[int(math.floor(sc * 100))] += 1

    n_ours_only = sum(1 for k in ours if k not in seen_in_base)
    want_base = max(0, p['target_total'] - n_ours_only - n_shared_kept)
    acc = 0
    cut_b = -10**9
    for b in sorted(hist.keys(), reverse=True):
        acc += hist[b]
        if acc >= want_base:
            cut_b = b
            break
    cut_sc = cut_b / 100.0
    del seen_in_base

    tsv = os.path.join(out_dir, '_merge.tsv')
    n = 0
    n_base = 0
    with open(tsv, 'w', encoding='utf8') as o:
        def w(k, v):
            o.write(f'{k}\t{math.exp((max(v, 1) + 0.5) / 1e4):.12g}\n')
        for l in open(base_tsv, encoding='utf8'):
            k, v = l.rstrip('\n').rsplit('\t', 1)
            vi = int(v)
            in_ours = k in ours
            if in_ours:
                vb, is_end, only_not = ours.pop(k)
            ok, sc, vs = eval_base(k, vi)
            if in_ours and not only_not:
                if ok:
                    w(k, logsumexp_int(vs, vb))
                    n += 1
                elif vb > 0:
                    w(k, vb)
                    n += 1
            else:
                if ok and sc >= cut_sc and n_base < want_base:
                    w(k, vs)
                    n += 1
                    n_base += 1
        for k, (vb, is_end, only_not) in ours.items():
            vo = vb + (0 if is_end else b_no_int)
            if vo > 0:
                w(k, vo)
                n += 1
    del ours
    gc.collect()

    subprocess.run([build_grammar, 'zh-hant-cantonese'],
                   stdin=open(tsv, 'rb'), cwd=out_dir, check=True)
    os.remove(tsv)
    gram_path = os.path.join(out_dir, 'zh-hant-cantonese.gram')
    sz = os.path.getsize(gram_path)
    assert sz <= 50_000_000, f'Exceeds 50,000,000 byte hard limit: {sz}'
    print(f'Built {gram_path}: n={n:,} ours_only={n_ours_only:,} shared={n_shared_kept:,} '
          f'cut={cut_sc:.2f} bytes={sz:,} ({sz/1e6:.2f}MB) in {time.time()-t0:.1f}s', flush=True)
    return gram_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-tsv', required=True, help='glyph-normalised dump of zh-hant-t-essay-bgw.gram')
    ap.add_argument('--yue-tsv', required=True, help='dump of our model mixed with Cantonese weight 0.7')
    ap.add_argument('--zh-tsv', required=True, help='dump of our model mixed with Cantonese weight 0.3')
    ap.add_argument('--essay', required=True, help='mixed essay (mix.py essay), before build_essay.py')
    ap.add_argument('--quick5-dict', required=True, help='cn_dicts/quick5.dict.yaml')
    ap.add_argument('--build-grammar', default='/opt/rime/bin/build_grammar')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--target-total', type=int, help='number of entries to keep')
    a = ap.parse_args()
    build_gram(a.base_tsv, a.yue_tsv, a.zh_tsv, a.essay, a.quick5_dict, a.build_grammar, a.out_dir, a.target_total)
