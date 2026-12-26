"""Download + clean Cantonese corpora into one-line-per-record UTF-8 text, resumable.

Each source becomes <out>/<name>.txt plus <name>.done.json (stats). A source with a .done.json is skipped.
Eval sentences (blocklist, exact CJK segments) are cut out of the text so the eval stays held out.

python prep_corpus.py --out /content/drive/MyDrive/rime-yue/corpus --blocklist eval_blocklist.txt \
    --sources cantonese_web,cantonese_sentences,hk_colloquial,hk_written
"""
import argparse, glob, hashlib, json, os, re, shutil, sys, time

SOURCES = {
    # name: (repo_id, allow_patterns, candidate text columns, note)
    "cantonese_web": ("jed351/Cantonese-Web-Data", ["no_quotes/*.parquet"], ["text"],
                      "Common Crawl Cantonese, MinHash dedup; no license declared on card"),
    "cantonese_sentences": ("raptorkwok/cantonese_sentences", ["data/train-*"], ["content"],
                            "HK forum sentences; no license declared on card"),
    "hk_colloquial": ("SolarisCipher/hk_content_corpus",
                      ["lihkg_posts_dedup_demoji_128.csv", "openrice_review_dedup_demoji.csv"], ["text"],
                      "LIHKG posts + OpenRice reviews; CC BY 4.0"),
    "hk_written": ("SolarisCipher/hk_content_corpus",
                   ["appledaily_article_dedup.csv", "thestandnews_article_dedup.csv", "hkcnews_article_dedup.csv",
                    "hkcitizenmedia_article_dedup.csv", "wiki_hk.csv"], ["text"],
                   "HK news + HK Wikipedia; CC BY 4.0"),
    "trad_mandarin": ("agentlans/traditional-chinese", ["taiwan-style-quality/*.jsonl.zst"], ["text", "content"],
                      "Taiwan Traditional Chinese, written Cantonese removed; ODC-By"),
}

if os.environ.get("PIPE_TEST"):
    SOURCES["cantonese_sentences"] = (SOURCES["cantonese_sentences"][0], ["data/train-00000-of-00005.parquet"],
                                      ["content"], "test")
    SOURCES["hk_written"] = (SOURCES["hk_written"][0], ["hkcnews_article_dedup.csv"], ["text"], "test")

# ASCII-only e-mail pattern: the former \S+@ backtracked quadratically on long unspaced Chinese lines
URL = re.compile(r"https?://\S+|www\.\S+|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\ufeff]")
WS = re.compile(r"[ \t\u3000\xa0]+")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]")
SEG = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]+")
# characters that exist only in Simplified Chinese (small, high-precision set)
SIMP_ONLY = set("\u8fd9\u4eec\u8bf4\u4e3a\u5bf9\u65f6\u4f1a\u8fc7\u8fd8\u6ca1\u4e24\u4ece\u5f00\u5173\u95e8\u95ee\u95f4\u8fdb\u8fd0\u52a8\u4e1c\u8f66\u7535\u8bdd\u89c1\u89c9\u8ba9\u8ba4\u8bc6\u8bed\u8bfb\u5199\u9898\u6837\u7ecf\u6d4e\u53d1\u73b0\u5e94\u8be5\u5b9e\u73b0\u4ea7\u4e1a\u52a1")


def clean_line(t, min_cjk):
    t = CTRL.sub("", URL.sub("", t))
    t = WS.sub(" ", t).strip()
    if len(CJK.findall(t)) < min_cjk:
        return None
    return t


def iter_texts(files, cols):
    for f in files:
        n = 0
        for x in _iter_file([f], cols):
            n += 1
            yield x
        print(f"  file {os.path.basename(f)}: {n:,} texts", flush=True)
        if not n:
            raise RuntimeError(f"no text read from {f}")


def _iter_file(files, cols):
    import pyarrow.parquet as pq
    for f in files:
        if f.endswith(".parquet"):
            pf = pq.ParquetFile(f)
            col = next((c for c in cols if c in pf.schema_arrow.names), None)
            if col is None:
                print("  skip (no text column)", f, pf.schema_arrow.names)
                continue
            for b in pf.iter_batches(columns=[col], batch_size=4096):
                for x in b.column(0).to_pylist():
                    if x:
                        yield x
        elif f.endswith(".csv"):
            import csv
            csv.field_size_limit(1 << 30)
            with open(f, encoding="utf8", errors="replace", newline="") as fh:
                r = csv.DictReader(fh)
                col = next((c for c in cols if c in (r.fieldnames or [])), None)
                for d in r:
                    if col and d.get(col):
                        yield d[col]
        elif ".jsonl" in f:
            import gzip, io
            if f.endswith(".zst"):
                import zstandard
                fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf8")
            else:
                fh = (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf8")
            with fh:
                for l in fh:
                    try:
                        d = json.loads(l)
                    except Exception:
                        continue
                    x = next((d[c] for c in cols if c in d and d[c]), None)
                    if x:
                        yield x
        elif f.endswith(".txt"):
            with open(f, encoding="utf8", errors="replace") as fh:
                yield from fh


STATUS = ""
WORK = "/tmp/hf_files"


def status(msg):
    if STATUS:
        t = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 8 * 3600))
        rec = dict(time_taipei=t, stage="corpus", msg=msg)
        json.dump(rec, open(os.path.join(STATUS, "progress.json"), "w"))
        with open(os.path.join(STATUS, "progress.log"), "a", encoding="utf8") as f:
            f.write(json.dumps(rec) + "\n")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(repo, pats, cache, work):
    """Real files only (Drive turns the HF cache's symlinks into tiny text files): VM disk first, checked
    against the hub's size/sha256, then a plain copy on Drive that later runtimes reuse."""
    import fnmatch
    from huggingface_hub import HfApi, hf_hub_download
    vm, keep = (os.path.join(r, repo.replace("/", "__")) for r in (work, cache))
    want = [x for x in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
            if hasattr(x, "size") and any(fnmatch.fnmatch(x.path, q) for q in pats)]
    if not want:
        raise RuntimeError(f"no files match {pats} in {repo}")
    out = []
    for x in sorted(want, key=lambda x: x.path):
        sha = x.lfs.sha256 if x.lfs else None

        def good(p):
            return os.path.isfile(p) and os.path.getsize(p) == x.size and (sha is None or _sha256(p) == sha)
        dst, saved = os.path.join(vm, x.path), os.path.join(keep, x.path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not good(dst):
            if os.path.isfile(saved) and os.path.getsize(saved) == x.size:
                shutil.copyfile(saved, dst)
            if not good(dst):
                hf_hub_download(repo, x.path, repo_type="dataset", local_dir=vm, force_download=True)
            if not good(dst):
                raise RuntimeError(f"corrupt download: {repo}/{x.path}")
        if not (os.path.isfile(saved) and os.path.getsize(saved) == x.size):
            os.makedirs(os.path.dirname(saved), exist_ok=True)
            shutil.copyfile(dst, saved + ".part")
            os.replace(saved + ".part", saved)
        out.append(dst)
    return out


CHUNK_DOCS = int(os.environ.get("CHUNK_DOCS", 100000))


def _save_json(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def process(name, out, cache, blocklist, min_cjk, max_chars, simp_max):
    """Resumable: every CHUNK_DOCS docs the kept text is closed into <out>/<name>.parts/chunk-NNNN.txt and a
    checkpoint is written, so a runtime restart only loses the current chunk (a few minutes of work)."""
    repo, pats, cols, note = SOURCES[name]
    done = os.path.join(out, name + ".done.json")
    if os.path.exists(done):
        print(f"[{name}] already done:", json.load(open(done))["kept_chars"], "CJK chars")
        return
    t0 = time.time()
    files = fetch(repo, pats, cache, WORK)
    print(f"[{name}] {len(files)} files from {repo} ({time.time()-t0:.0f}s)", flush=True)
    pdir = os.path.join(out, name + ".parts")
    os.makedirs(pdir, exist_ok=True)
    ck = os.path.join(pdir, "checkpoint.json")
    if os.path.exists(ck):
        state = json.load(open(ck))
    else:
        state = dict(docs_done=0, chunks=0, seconds=0,
                     st=dict(source=repo, note=note, docs=0, lines_in=0, kept_lines=0, kept_chars=0, dup=0,
                             blocked=0, simplified=0, short=0))
    st = state["st"]
    seen = set()
    for i in range(state["chunks"]):          # rebuild the dedup set from finished chunks
        with open(os.path.join(pdir, f"chunk-{i:04d}.txt"), encoding="utf8") as f:
            for line in f:
                seen.add(hashlib.blake2b(line.rstrip("\n").encode(), digest_size=8).digest())
    skip = state["docs_done"]
    if skip:
        print(f"[{name}] resuming after {skip:,} docs ({state['chunks']} chunks, "
              f"{st['kept_chars']/1e6:.0f}M CJK chars)", flush=True)
        status(f"{name}: resuming after {skip:,} docs, {st['kept_chars']/1e6:.0f}M CJK chars kept")
    tick = [time.time()]

    def open_chunk():
        return open(os.path.join(pdir, f"chunk-{state['chunks']:04d}.txt.part"), "w", encoding="utf8")

    def close_chunk(w):
        w.close()
        k = state["chunks"]
        os.replace(os.path.join(pdir, f"chunk-{k:04d}.txt.part"), os.path.join(pdir, f"chunk-{k:04d}.txt"))
        state["chunks"] = k + 1
        state["docs_done"] = st["docs"]
        state["seconds"] += round(time.time() - tick[0])
        tick[0] = time.time()
        _save_json(ck, state)

    w = open_chunk()
    n_in = 0
    finished = True
    for doc in iter_texts(files, cols):
        n_in += 1
        if n_in <= skip:
            continue
        st["docs"] += 1
        for raw in str(doc).split("\n"):
            st["lines_in"] += 1
            t = clean_line(raw, min_cjk)
            if t is None:
                st["short"] += 1
                continue
            h = hashlib.blake2b(t.encode(), digest_size=8).digest()
            if h in seen:
                st["dup"] += 1
                continue
            seen.add(h)
            if sum(c in SIMP_ONLY for c in t) > simp_max:
                st["simplified"] += 1
                continue
            if blocklist:
                hit = [x for x in SEG.findall(t) if x in blocklist]
                if hit:
                    st["blocked"] += len(hit)
                    for x in hit:
                        t = t.replace(x, "\u3000")   # cut the eval sentence out, keep the rest
            w.write(t + "\n")
            st["kept_lines"] += 1
            st["kept_chars"] += len(CJK.findall(t))
        if st["docs"] % CHUNK_DOCS == 0:
            close_chunk(w)
            w = open_chunk()
            print(f"  {name}: {st['docs']:,} docs, {st['kept_chars']/1e6:.0f}M CJK chars kept (saved)", flush=True)
            status(f"{name}: {st['docs']:,} docs, {st['kept_chars']/1e6:.0f}M CJK chars kept (saved)")
        if max_chars and st["kept_chars"] >= max_chars:
            break
    close_chunk(w)
    final = os.path.join(out, name + ".txt")
    with open(final + ".part", "wb") as o:
        for i in range(state["chunks"]):
            with open(os.path.join(pdir, f"chunk-{i:04d}.txt"), "rb") as f:
                shutil.copyfileobj(f, o, 16 << 20)
    os.replace(final + ".part", final)
    st["seconds"] = state["seconds"]
    _save_json(done, st)
    shutil.rmtree(pdir, ignore_errors=True)
    print(f"[{name}] done", st, flush=True)
    status(f"{name} done: {st['kept_chars']/1e6:.0f}M CJK chars in {st['seconds']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/content/hf_cache")
    ap.add_argument("--blocklist", default="")
    ap.add_argument("--sources", default="cantonese_web,cantonese_sentences,hk_colloquial,hk_written")
    ap.add_argument("--min-cjk", type=int, default=4)
    ap.add_argument("--simp-max", type=int, default=1, help="drop lines with more Simplified-only chars than this")
    ap.add_argument("--status", default="")
    ap.add_argument("--work", default="/tmp/hf_files", help="VM-disk folder for downloads")
    ap.add_argument("--max-chars", default="", help="per-source cap, e.g. name=3e8,other=1e7")
    a = ap.parse_args()
    STATUS = a.status
    WORK = a.work
    os.makedirs(a.out, exist_ok=True)
    bl = set(open(a.blocklist, encoding="utf8").read().split("\n")) if a.blocklist else set()
    caps = {k: int(float(v)) for k, v in (x.split("=") for x in a.max_chars.split(",") if x)}
    for n in a.sources.split(","):
        process(n.strip(), a.out, a.cache, bl, a.min_cjk, caps.get(n.strip(), 0), a.simp_max)
