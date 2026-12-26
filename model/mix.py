"""Mix Cantonese (yue) and written Chinese (zh) statistics into a new essay and a new .gram.

Both groups are normalised by their own size, then mixed with weight lam (share of yue):
    value = lam * c_yue / N_yue * N + (1 - lam) * c_zh / N_zh * N,   N = N_yue + N_zh
With lam = N_yue / N this equals counting the two corpora concatenated.

essay: python mix.py essay --base essay-cantonese.txt --yue a.freq b.freq --zh c.freq \
         --yue-chars 7e8 --zh-chars 9e8 --lam 0.5 --out essay.lam0.5.txt
gram:  python mix.py gram --yue dirA dirB --zh dirC --yue-chars ... --zh-chars ... --lam 0.5 \
         --min 750,500,200,100,50 --shards 512 --out-tsv x.tsv [--build-grammar /opt/rime/bin/build_grammar]
"""
import argparse, json, os, subprocess, sys
from collections import defaultdict


def read_freq(paths):
    """rime-frequency output: term<TAB>code<TAB>freq. Sum over files."""
    c = defaultdict(int)
    for p in paths:
        with open(p, encoding="utf8") as f:
            for l in f:
                x = l.rstrip("\n").split("\t")
                if len(x) >= 3 and x[2].isdigit():
                    c[x[0]] += int(x[2])
    return c


def cmd_essay(a):
    NY, NZ = float(a.yue_chars), float(a.zh_chars)
    N = NY + NZ
    cy, cz = read_freq(a.yue), read_freq(a.zh)
    base = []
    for l in open(a.base, encoding="utf8"):
        x = l.rstrip("\r\n").split("\t")
        base.append(x)
    old_total = sum(float(x[1]) for x in base if len(x) > 1 and x[1].replace(".", "", 1).isdigit())
    vals = []
    for x in base:
        if len(x) < 2:
            vals.append(None)
            continue
        w = x[0]
        vals.append(a.lam * cy.get(w, 0) / NY * N + (1 - a.lam) * cz.get(w, 0) / NZ * N)
    new_total = sum(v for v in vals if v)
    scale = old_total / new_total if a.keep_scale and new_total else 1.0
    with open(a.out, "w", encoding="utf8") as o:
        for x, v in zip(base, vals):
            if v is None:
                o.write("\t".join(x) + "\n")
            else:
                o.write(f"{x[0]}\t{int(round(v * scale))}\n")
    nz = sum(1 for v in vals if v)
    print(f"essay lam={a.lam}: {len(base)} entries, {nz} non-zero, scale={scale:.4g} -> {a.out}")


def read_shard(path, out, w):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf8") as f:
        for l in f:
            k, _, v = l.rstrip("\n").rpartition("\t")
            out[k] += int(v) * w


def ngram_len(k):
    return len(k)  # keys are Han chars plus '$' sentence end, one code point each


def cmd_gram(a):
    NY, NZ = float(a.yue_chars), float(a.zh_chars)
    N = NY + NZ
    wy, wz = a.lam * N / NY, (1 - a.lam) * N / NZ
    mins = dict(zip(range(2, 7), (int(x) for x in a.min.split(","))))
    kept = defaultdict(int)
    tmp = a.out_tsv + ".partial"
    with open(tmp, "w", encoding="utf8") as o:
        for s in range(a.shards):
            acc = defaultdict(float)
            name = f"shard-{s:04d}.tsv"
            for d in a.yue:
                read_shard(os.path.join(d, name), acc, wy)
            for d in a.zh:
                read_shard(os.path.join(d, name), acc, wz)
            for k, v in acc.items():
                n = ngram_len(k)
                if n in mins and v >= mins[n]:
                    o.write(f"{k}\t{int(round(v))}\n")
                    kept[n] += 1
            if s % 64 == 0:
                print(f"  shard {s}/{a.shards}", dict(kept), flush=True)
    os.replace(tmp, a.out_tsv)
    print("gram lam", a.lam, "kept", dict(kept), "->", a.out_tsv)
    if a.build_grammar:
        lang = a.language
        d = os.path.dirname(os.path.abspath(a.out_tsv))
        with open(a.out_tsv, "rb") as f:
            subprocess.run([a.build_grammar, lang], stdin=f, cwd=d, check=True)
        print("built", os.path.join(d, lang + ".gram"), os.path.getsize(os.path.join(d, lang + ".gram")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("essay")
    e.add_argument("--base", required=True)
    e.add_argument("--keep-scale", action="store_true", default=True)
    g = sp.add_parser("gram")
    g.add_argument("--min", default="750,500,200,100,50")
    g.add_argument("--shards", type=int, default=512)
    g.add_argument("--out-tsv", required=True)
    g.add_argument("--build-grammar", default="")
    g.add_argument("--language", default="zh-hant-cantonese")
    for p in (e, g):
        p.add_argument("--yue", nargs="+", required=True)
        p.add_argument("--zh", nargs="+", required=True)
        p.add_argument("--yue-chars", required=True)
        p.add_argument("--zh-chars", required=True)
        p.add_argument("--lam", type=float, required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"essay": cmd_essay, "gram": cmd_gram}[a.cmd](a)
