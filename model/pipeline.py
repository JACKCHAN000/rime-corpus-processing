"""Resumable pipeline: corpora -> per-source counts -> lambda grid -> new essay + .gram.

Everything durable lives under --drive (Google Drive). /content only holds a local copy of the corpus file
being counted and the Rime/Rust build. Every stage writes a .done marker; re-running skips finished work.

python pipeline.py --drive /content/drive/MyDrive/rime-yue --stage all
stages: setup corpus count baseline grid final  (or all)
"""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
YUE = ["cantonese_web", "cantonese_sentences", "hk_colloquial"]
ZH = ["hk_written", "trad_mandarin"]
DEFAULT_MIN = "750,500,200,100,50"          # same as rime-char-gram-builder defaults
SOURCE_MIN = "40,30,15,8,4"                 # per-source cut before mixing (keeps temp files small)
if os.environ.get("PIPE_TEST"):             # tiny end-to-end smoke test
    YUE, ZH, SOURCE_MIN = ["cantonese_sentences"], ["hk_written"], "2,2,2,2,2"


def raise_nofile():
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)


def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


STATUS = None


def status(stage, msg):
    """Progress breadcrumb on Drive (logs/progress.json + progress.log), read by the 30-min report job."""
    if not STATUS:
        return
    t = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 8 * 3600))
    rec = dict(time_taipei=t, stage=stage, msg=msg)
    json.dump(rec, open(os.path.join(STATUS, "progress.json"), "w"))
    with open(os.path.join(STATUS, "progress.log"), "a", encoding="utf8") as f:
        f.write(json.dumps(rec) + "\n")


def mem_avail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 8 << 30


def map_keys():
    """Bigger in-memory maps on high-RAM runtimes -> fewer spill files (~150 B/key, use 40% of free RAM)."""
    k = int(mem_avail() * 0.4 / ((os.cpu_count() or 2) * 150))
    return max(1_000_000, min(k, 20_000_000))


def done(path):
    return os.path.exists(path + ".done")


def mark(path, info=None):
    json.dump(info or {}, open(path + ".done", "w"), ensure_ascii=False, indent=1)


class P:
    def __init__(self, a):
        self.a = a
        self.drive = a.drive
        self.local = a.local
        self.rime = a.rime
        for d in ["cache", "corpus", "counts", "grid", "output", "logs"]:
            os.makedirs(os.path.join(self.drive, d), exist_ok=True)
        os.makedirs(self.local, exist_ok=True)
        self.q5 = os.path.join(self.local, "Rime-Quick5-Setup")
        self.rcp = os.path.join(self.local, "rime-corpus-processing")
        self.bin_freq = os.path.join(self.local, "bin", "rime-frequency")
        self.bin_gram = os.path.join(self.local, "bin", "rime-char-gram-builder")
        self.eval = os.path.join(HERE, "eval", "eval_sets.json")

    # ---------- setup ----------
    def setup(self):
        cache = os.path.join(self.drive, "cache")
        rt = os.path.join(cache, "rime-build.tar.gz")
        if not os.path.exists(f"{self.rime}/bin/build_grammar"):
            if os.path.exists(rt):
                sh(f"sudo mkdir -p {self.rime} && sudo tar -xzf {rt} -C {self.rime}")
            else:
                sh(["bash", os.path.join(HERE, "build_rime.sh")], env=dict(os.environ, PREFIX=self.rime))
                sh(f"tar -czf {rt} -C {self.rime} .")
        # restored-from-cache builds have no ld.so entry (e.g. after a Colab runtime restart): register the libs
        sh(f"echo {self.rime}/lib | sudo tee /etc/ld.so.conf.d/rime.conf >/dev/null && sudo ldconfig")
        sh("sudo apt-get install -y -qq libboost-regex-dev libgoogle-glog-dev libleveldb-dev libmarisa-dev "
           "libopencc-dev libyaml-cpp-dev gcc >/dev/null")
        for repo, d in [("JACKCHAN000/Rime-Quick5-Setup", self.q5), ("JACKCHAN000/rime-corpus-processing", self.rcp)]:
            if not os.path.isdir(d):
                sh(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}.git", d])
        bt = os.path.join(cache, "rust-bin.tar.gz")
        if not (os.path.exists(self.bin_freq) and os.path.exists(self.bin_gram)):
            os.makedirs(os.path.dirname(self.bin_freq), exist_ok=True)
            if os.path.exists(bt):
                sh(f"tar -xzf {bt} -C {os.path.dirname(self.bin_freq)}")
            else:
                if not shutil.which("cargo") and not os.path.exists(os.path.expanduser("~/.cargo/bin/cargo")):
                    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null")
                cargo = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")
                for m, b in [("frequency", "rime-frequency"), ("rime-gram", "rime-char-gram-builder")]:
                    sh([cargo, "build", "-q", "--release", "--manifest-path", f"{self.rcp}/{m}/Cargo.toml"])
                    shutil.copy(f"{self.rcp}/{m}/target/release/{b}", os.path.dirname(self.bin_freq))
                sh(f"tar -czf {bt} -C {os.path.dirname(self.bin_freq)} rime-frequency rime-char-gram-builder")
        # essay in rime-frequency's term<TAB>code<TAB>freq form
        src = os.path.join(self.local, "essay.src.tsv")
        if not os.path.exists(src):
            with open(os.path.join(self.q5, "essay-cantonese.txt"), encoding="utf8") as f, \
                    open(src, "w", encoding="utf8") as o:
                for l in f:
                    x = l.rstrip("\r\n").split("\t")
                    if len(x) >= 2 and x[0]:
                        o.write(f"{x[0]}\tx\t{int(float(x[1]))}\n")
        print("setup ok")

    # ---------- corpus ----------
    def corpus(self):
        bl = os.path.join(self.local, "eval_blocklist.txt")
        ev = json.load(open(self.eval, encoding="utf8"))
        open(bl, "w", encoding="utf8").write("\n".join(sorted({x for k, v in ev.items() if k != "note" for x in v})))
        caps = self.a.max_chars
        sh([sys.executable, os.path.join(HERE, "prep_corpus.py"), "--status", STATUS, "--out", os.path.join(self.drive, "corpus"),
            "--cache", os.path.join(self.drive, "cache", "files"), "--work", os.path.join(self.local, "hf_files"), "--blocklist", bl,
            "--sources", ",".join(YUE + ZH)] + (["--max-chars", caps] if caps else []))
        shutil.rmtree(os.path.join(self.local, "hf_files"), ignore_errors=True)

    def chars(self, names):
        return sum(json.load(open(os.path.join(self.drive, "corpus", n + ".done.json")))["kept_chars"] for n in names)

    # ---------- count ----------
    def count(self):
        for n in YUE + ZH:
            out = os.path.join(self.drive, "counts", n)
            if done(out):
                print(f"[count] {n} done")
                continue
            status("count", f"counting {n}")
            t0 = time.time()
            local_txt = os.path.join(self.local, n + ".txt")
            shutil.copy(os.path.join(self.drive, "corpus", n + ".txt"), local_txt)
            freq_local = os.path.join(self.local, n + ".freq")
            sh([self.bin_freq, "--corpus", local_txt, "--source", os.path.join(self.local, "essay.src.tsv"),
                "--output", freq_local, "--filtered-output", "/dev/null", "--low-frequency-threshold", "0",
                "--same-code-filter-threshold", "0", "--threads", str(os.cpu_count())])
            work = os.path.join(self.local, "gramwork", n)
            mins = SOURCE_MIN.split(",")
            sh([self.bin_gram, "--corpus", local_txt, "--work-dir", work, "--output-dir", work + "_out",
                "--skip-build", "--shards", str(self.a.shards), "--map-keys", str(map_keys()),
                "--min-count-2", mins[0], "--min-count-3", mins[1], "--min-count-4", mins[2],
                "--min-count-5", mins[3], "--min-count-6", mins[4]])
            shutil.copy(freq_local, out + ".freq")
            with tarfile.open(out + ".shards.tar", "w") as t:
                t.add(os.path.join(work, "shard-results"), arcname="shard-results")
            for p in [local_txt, freq_local]:
                os.remove(p)
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(work + "_out", ignore_errors=True)
            mark(out, dict(seconds=round(time.time() - t0)))
            status("count", f"{n} counted in {time.time()-t0:.0f}s")
            print(f"[count] {n} finished in {time.time()-t0:.0f}s", flush=True)

    def shard_dirs(self, names):
        dirs = []
        for n in names:
            d = os.path.join(self.local, "shards", n)
            if not os.path.isdir(d):
                os.makedirs(d)
                with tarfile.open(os.path.join(self.drive, "counts", n + ".shards.tar")) as t:
                    t.extractall(d)
            dirs.append(os.path.join(d, "shard-results"))
        return dirs

    # ---------- eval helpers ----------
    def run_eval(self, essay, gram, splits, label):
        sys.path.insert(0, HERE)
        import rime_eval
        ev = json.load(open(self.eval, encoding="utf8"))
        return rime_eval.run_eval(self.rime, self.q5, os.path.join(self.local, "evalwork"), essay, gram,
                                  {k: ev[k] for k in splits}, label)

    def baseline(self):
        out = os.path.join(self.drive, "grid", "baseline.json")
        if os.path.exists(out):
            print(open(out).read()[:600])
            return
        r0 = self.run_eval(os.path.join(self.q5, "essay-cantonese.txt"), None,
                           ["yue_dev", "zh_dev", "yue_test", "zh_test"], "no_gram")
        r1 = self.run_eval(os.path.join(self.q5, "essay-cantonese.txt"),
                           os.path.join(self.q5, "zh-hant-cantonese.gram"),
                           ["yue_dev", "zh_dev", "yue_test", "zh_test"], "current")
        json.dump(dict(no_gram=r0, current=r1), open(out, "w"), ensure_ascii=False, indent=1)

    def build_essay(self, le):
        gd = os.path.join(self.drive, "builds", f"essay_{le}")
        os.makedirs(gd, exist_ok=True)
        essay = os.path.join(gd, "essay-cantonese.txt")
        if not os.path.exists(essay):
            sh([sys.executable, os.path.join(HERE, "mix.py"), "essay", "--base",
                os.path.join(self.q5, "essay-cantonese.txt"),
                "--yue"] + [os.path.join(self.drive, "counts", n + ".freq") for n in YUE] +
               ["--zh"] + [os.path.join(self.drive, "counts", n + ".freq") for n in ZH] +
               ["--yue-chars", str(self.chars(YUE)), "--zh-chars", str(self.chars(ZH)), "--lam", str(le),
                "--out", essay + ".tmp"])
            os.replace(essay + ".tmp", essay)
        return essay

    def build_gram(self, lg):
        gd = os.path.join(self.drive, "builds", f"gram_{lg}")
        os.makedirs(gd, exist_ok=True)
        gram = os.path.join(gd, "zh-hant-cantonese.gram")
        if not os.path.exists(gram):
            sh([sys.executable, os.path.join(HERE, "mix.py"), "gram", "--yue"] + self.shard_dirs(YUE) +
               ["--zh"] + self.shard_dirs(ZH) +
               ["--yue-chars", str(self.chars(YUE)), "--zh-chars", str(self.chars(ZH)), "--lam", str(lg),
                "--min", self.a.gram_min, "--shards", str(self.a.shards),
                "--out-tsv", os.path.join(gd, "mix.tsv"), "--build-grammar", f"{self.rime}/bin/build_grammar"])
            os.remove(os.path.join(gd, "mix.tsv"))
        return gram

    def build_all(self, les, lgs):
        """Each essay depends only on lam_essay and each gram only on lam_gram: build each once, in parallel."""
        from concurrent.futures import ThreadPoolExecutor
        self.shard_dirs(YUE + ZH)                       # extract tars once, before threads start
        jobs = [(self.build_essay, x) for x in sorted(set(les))] + [(self.build_gram, x) for x in sorted(set(lgs))]
        n = max(1, min(len(jobs), os.cpu_count() or 2, int(mem_avail() / (4 << 30)) or 1))
        status("grid", f"building {len(jobs)} essay/gram files with {n} parallel jobs")
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda j: j[0](j[1]), jobs))

    # ---------- grid ----------
    def grid(self):
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0, HERE)
        import rime_eval
        lams = [float(x) for x in self.a.lams.split(",")]
        todo = [(le, lg) for le in lams for lg in lams
                if not os.path.exists(os.path.join(self.drive, "grid", f"e{le}_g{lg}.json"))]
        if not todo:
            return
        self.build_all([le for le, _ in todo], [lg for _, lg in todo])
        os.makedirs(os.path.join(self.local, "evalwork"), exist_ok=True)
        rime_eval.build_harness(self.rime, os.path.join(self.local, "evalwork"))   # compile once

        def one(c):
            le, lg = c
            tag = f"e{le}_g{lg}"
            gram = self.build_gram(lg)
            r = self.run_eval(self.build_essay(le), gram, ["yue_dev", "zh_dev"], tag)
            status("grid", f"{tag}: yue_dev {r['sets']['yue_dev']['sent_acc']:.1%}, "
                           f"zh_dev {r['sets']['zh_dev']['sent_acc']:.1%}")
            r.update(lam_essay=le, lam_gram=lg, gram_bytes=os.path.getsize(gram))
            json.dump(r, open(os.path.join(self.drive, "grid", tag + ".json"), "w"), ensure_ascii=False, indent=1)

        n = max(1, min(len(todo), os.cpu_count() or 2))
        status("grid", f"evaluating {len(todo)} combinations with {n} parallel jobs")
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(one, todo))

    def table(self):
        rows = []
        for f in sorted(glob.glob(os.path.join(self.drive, "grid", "e*_g*.json"))):
            r = json.load(open(f))
            y, z = r["sets"]["yue_dev"]["sent_acc"], r["sets"]["zh_dev"]["sent_acc"]
            rows.append((self.a.w_yue * y + (1 - self.a.w_yue) * z, r["lam_essay"], r["lam_gram"], y, z,
                         r["gram_bytes"]))
        rows.sort(reverse=True)
        print("score  lam_essay lam_gram  yue_dev  zh_dev  gram_MB")
        for s, le, lg, y, z, b in rows:
            print(f"{s:.3f}  {le:9} {lg:8}  {y:.1%}   {z:.1%}  {b/1e6:.0f}")
        return rows

    # ---------- final ----------
    def final(self):
        rows = self.table()
        _, le, lg, *_ = rows[0]
        essay, gram = self.build_essay(le), self.build_gram(lg)
        r = self.run_eval(essay, gram, ["yue_test", "zh_test"], "final")
        r.update(lam_essay=le, lam_gram=lg, corpus_chars=dict(yue=self.chars(YUE), zh=self.chars(ZH)),
                 sources={n: json.load(open(os.path.join(self.drive, "corpus", n + ".done.json")))
                          for n in YUE + ZH})
        od = os.path.join(self.drive, "output")
        shutil.copy(essay, od)
        shutil.copy(gram, od)
        base = os.path.join(self.drive, "grid", "baseline.json")
        if os.path.exists(base):
            r["baseline"] = {k: {s: v["sets"][s]["sent_acc"] for s in v["sets"]}
                             for k, v in json.load(open(base)).items()}
        json.dump(r, open(os.path.join(od, "report.json"), "w"), ensure_ascii=False, indent=1)
        print("OUTPUT:", od, os.listdir(od))
        status("final", "DONE " + ", ".join(f"{k} {v['sent_acc']:.1%}" for k, v in r["sets"].items()))
        print(json.dumps({k: r[k] for k in ["lam_essay", "lam_gram", "baseline"] if k in r}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--local", default="/content/work")
    ap.add_argument("--rime", default="/opt/rime")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--lams", default="0.3,0.5,0.7", help="share of Cantonese in the mix")
    ap.add_argument("--w-yue", type=float, default=0.5, help="weight of Cantonese dev accuracy when choosing")
    ap.add_argument("--gram-min", default=DEFAULT_MIN)
    ap.add_argument("--shards", type=int, default=128, help="rime-char-gram-builder partitions (power of 2)")
    ap.add_argument("--max-chars", default="", help="per-source caps, e.g. trad_mandarin=4e8")
    a = ap.parse_args()
    STATUS = os.path.join(a.drive, "logs")
    os.environ["LD_LIBRARY_PATH"] = f"{a.rime}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.makedirs(STATUS, exist_ok=True)
    print("nofile limit", raise_nofile(), "cpus", os.cpu_count(), "mem_avail_GB", mem_avail() >> 30,
          "map_keys", map_keys())
    p = P(a)
    stages = ["setup", "corpus", "count", "baseline", "grid", "final"] if a.stage == "all" else a.stage.split(",")
    for s in stages:
        print(f"===== {s} =====", flush=True)
        status(s, "started")
        try:
            getattr(p, s)()
        except Exception as e:
            status(s, f"FAILED: {type(e).__name__}: {str(e)[:300]}")
            raise
        status(s, "finished")
