"""Whole-sentence Quick5 (Sucheng) evaluation through real librime + octagram.

Input to Rime = concatenation of each character's quick5 code (no delimiters), as a user
typing a sentence char by char without selecting. Metric = first candidate == gold sentence.

python rime_eval.py --rime /opt/rime --quick5 <Rime-Quick5-Setup dir> --work <dir> \
    --essay <essay-cantonese.txt> --gram <x.gram or none> --eval eval/eval_sets.json \
    --splits yue_val,zh_val,yue_test,zh_test --out result.json
"""
import argparse, json, os, shutil, subprocess, sys, time

HARNESS = r'''
#include <rime_api.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
int main(int a,char**v){ RimeApi*r=rime_get_api(); RIME_STRUCT(RimeTraits,t);
 t.shared_data_dir=v[1];t.user_data_dir=v[1];t.app_name="rime.eval";t.min_log_level=2;t.log_dir="";
 r->setup(&t);r->initialize(&t); if(r->start_maintenance(1)) r->join_maintenance_thread();
 if(!strcmp(v[2],"deploy")){r->finalize();return 0;}
 RimeSessionId s=r->create_session(); if(!r->select_schema(s,v[2])){fprintf(stderr,"schema fail\n");return 1;}
 r->set_option(s,"ascii_mode",0); static char l[8192];
 while(fgets(l,sizeof l,stdin)){l[strcspn(l,"\n")]=0; r->clear_composition(s);
  struct timespec x,y; clock_gettime(CLOCK_MONOTONIC,&x); r->set_input(s,l);
  RIME_STRUCT(RimeContext,c); r->get_context(s,&c); clock_gettime(CLOCK_MONOTONIC,&y);
  printf("%s\t%.3f\n", c.menu.num_candidates?c.menu.candidates[0].text:"",
         (y.tv_sec-x.tv_sec)*1e3+(y.tv_nsec-x.tv_nsec)/1e6); fflush(stdout); r->free_context(&c);}
 r->destroy_session(s); r->finalize(); return 0;}
'''


# Settings the released model was tuned with (same values as rime-gram/examples/grammar.yaml)
GRAMMAR = dict(collocation_min_length=3, collocation_max_length=4, collocation_penalty=-12,
               weak_collocation_penalty=-18, non_collocation_penalty=-13, rear_penalty=-20)


def build_harness(rime, work):
    exe = os.path.join(work, "rime_eval_bin")
    if not os.path.exists(exe):
        src = os.path.join(work, "rime_eval.c")
        open(src, "w").write(HARNESS)
        subprocess.check_call(["gcc", src, f"-I{rime}/include", f"-L{rime}/lib", "-lrime",
                               f"-Wl,-rpath,{rime}/lib", "-o", exe]
                              + os.environ.get("EXTRA_LDFLAGS", "").split())
    return exe


def load_codes(quick5):
    code, body = {}, False
    for l in open(os.path.join(quick5, "cn_dicts", "quick5.dict.yaml"), encoding="utf8"):
        l = l.rstrip("\r\n")
        if l == "...":
            body = True
            continue
        if body and "\t" in l:
            p = l.split("\t")
            if len(p[0]) == 1 and p[1].isalpha():
                code.setdefault(p[0], p[1])
    return code


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


SCHEMA = """schema: {{schema_id: {sid}, name: {sid}, version: '1'}}
switches: [{{name: ascii_mode, reset: 0, states: [a, b]}}]
engine:
  processors: [speller, express_editor]
  segmentors: [abc_segmentor, fallback_segmentor]
  translators: [script_translator]
speller: {{alphabet: abcdefghijklmnopqrstuvwxyz, delimiter: " '"}}
translator:
  dictionary: quick5.extended
  vocabulary: essay-cantonese
  prism: quick5
  enable_user_dict: false
  enable_completion: true
  initial_quality: 1.2
  contextual_suggestions: true
  max_homophones: 7
{grammar}"""


def prepare_userdir(quick5, ud, essay, gram, lang="zh-hant-cantonese", grammar=None):
    """Fresh Rime user dir with the Quick5 dictionaries + given essay and gram. Returns schema id."""
    if os.path.exists(ud):
        shutil.rmtree(ud)
    os.makedirs(ud)
    for f in ["cn_dicts", "quick5.extended.dict.yaml", "symbols_cantonese.yaml"]:
        s = os.path.join(quick5, f)
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(ud, f))
        elif os.path.exists(s):
            shutil.copy(s, ud)
    shutil.copy(essay, os.path.join(ud, "essay-cantonese.txt"))
    g = ""
    if gram:
        shutil.copy(gram, os.path.join(ud, lang + ".gram"))
        g = f"grammar:\n  language: {lang}\n" + "".join(f"  {k}: {v}\n" for k, v in {**GRAMMAR, **(grammar or {})}.items())
    open(os.path.join(ud, "q5eval.schema.yaml"), "w").write(SCHEMA.format(sid="q5eval", grammar=g))
    open(os.path.join(ud, "default.yaml"), "w").write(
        "config_version: '1'\nschema_list:\n  - schema: q5eval\nmenu: {page_size: 9}\n")
    return "q5eval"


def run_eval(rime, quick5, work, essay, gram, sets, label="", grammar=None):
    """sets: {name: [sentences]}. One deploy, every set evaluated. Returns {name: metrics}."""
    os.makedirs(work, exist_ok=True)
    exe = build_harness(rime, work)
    ud = os.path.join(work, "ud_" + (label or "x"))
    sid = prepare_userdir(quick5, ud, essay, gram, grammar=grammar)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{rime}/lib")
    t0 = time.time()
    subprocess.run([exe, ud, "deploy"], env=env, check=True, capture_output=True)
    deploy_s = time.time() - t0
    code = load_codes(quick5)
    out = {}
    for name, sents in sets.items():
        ss = [s for s in sents if all(c in code for c in s)]
        inp = "\n".join("".join(code[c] for c in s) for s in ss) + "\n"
        p = subprocess.run([exe, ud, sid], env=env, input=inp.encode(), capture_output=True, check=True)
        rows = [x.split("\t") for x in p.stdout.decode("utf8", "replace").rstrip("\n").split("\n")][-len(ss):]
        hyp = [r[0] for r in rows]
        lat = sorted(float(r[1]) for r in rows)
        ok = sum(h == g for h, g in zip(hyp, ss))
        err = sum(lev(h, g) for h, g in zip(hyp, ss))
        n = sum(map(len, ss))
        out[name] = dict(n=len(ss), sent_acc=ok / len(ss), char_acc=1 - err / n,
                         p50_ms=lat[len(lat) // 2], p95_ms=lat[int(0.95 * len(lat))],
                         errors=[[g, h] for g, h in zip(ss, hyp) if g != h])
        print(f"[{label}] {name}: n={len(ss)} sent {ok/len(ss):.1%} char {1-err/n:.1%} "
              f"p95 {out[name]['p95_ms']:.1f}ms", flush=True)
    shutil.rmtree(ud, ignore_errors=True)
    return dict(label=label, essay=essay, gram=gram, deploy_s=round(deploy_s, 1), sets=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rime", default="/opt/rime")
    ap.add_argument("--quick5", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--essay", required=True)
    ap.add_argument("--gram", default="")
    ap.add_argument("--eval", required=True, help="eval/eval_sets.json")
    ap.add_argument("--splits", default="yue_test,zh_test")
    ap.add_argument("--label", default="run")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one octagram setting, e.g. --set weak_collocation_penalty=-20")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ev = json.load(open(a.eval, encoding="utf8"))
    res = run_eval(a.rime, a.quick5, a.work, a.essay, a.gram if a.gram not in ("", "none") else None,
                   {k: ev[k] for k in a.splits.split(",")}, a.label, dict(x.split("=", 1) for x in a.set))
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
