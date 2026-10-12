"""
05_benchmark (v2 harness) — one benchmark for base / v1 / v2, answers verified by execution or math-verify.

Suites (name: protocol)
  gsm8k_think      GSM8K test (all 1,319), thinking on, 1 sample @ T=1.0/top_p .95/top_k 64, numeric match
  gsm8k_nothink    GSM8K test, thinking off, greedy
  math500_think    MATH-500 (all 500), thinking on, 4 samples (pass@1 = mean), math-verify on the final answer
  math500_nothink  MATH-500, thinking off, greedy
  excel            synthetic formula tasks (bench_excel_v2.jsonl): formula -> xlsx -> LibreOffice -> value check
  excel_code       synthetic openpyxl tasks: run as an unprivileged user (no Drive access) -> recalc -> checks
  srl_single       v1's 120 SpreadsheetBench-Verified single-shot formula tasks (continuity with v1)
  sb_agentic       SpreadsheetBench test cases (Spreadsheet-RL split), gradable subset, tool-using agent, all cells
  sbv_agentic      SpreadsheetBench-Verified (400), gradable subset, tool-using agent
Dev suites (checkpoint selection only, never reported as results):
  math_dev         200 MATH test problems outside MATH-500, thinking on, 1 sample
  excel_dev        synthetic formula tasks from a separate seed
  agent_dev        held-out ExcelForum tasks (data/splits.is_dev), tool-using agent
Math suites use no system prompt and the standard "reason step by step ... \\boxed{}" instruction; Excel suites use
the spreadsheet system prompt with thinking off. Every report pins sha256 of each item set plus harness/engine meta,
and stores full outputs (gzip JSON) so results can be re-scored offline.

Usage (vLLM venv):
  /content/venv-vllm/bin/python colab/05_benchmark.py --prepare
  /content/venv-vllm/bin/python colab/05_benchmark.py --label base --model google/gemma-4-E4B-it --suites all
  /content/venv-vllm/bin/python colab/05_benchmark.py --label v1 --model /content/models/v1-merged --suites all
"""
import argparse, glob, gzip, hashlib, json, os, platform, random, shutil, subprocess, sys, tempfile, time, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evalkit.sheets import recalc, values_equal, parse_answer, xlfn, as_cell_value, cells_in
from evalkit.chat import render, split_thinking
from evalkit.mathscore import MATH_PROMPT, math_equal, extract_number, gsm8k_gold, numbers_equal, HAVE_MATH_VERIFY
from evalkit.engine import make_engine, run_and_exit, THINK_SAMPLING

SYSTEM_XL = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
OUT_DIR = "/content/drive/MyDrive/gemma-e4b-lattice/bench_v2"
SETS_DIR = "/content/drive/MyDrive/gemma-e4b-lattice/bench_v2/sets"
SRL_ROOT = "/content/srl"
ALL = ["gsm8k_think", "gsm8k_nothink", "math500_think", "math500_nothink", "excel", "excel_code", "srl_single",
       "sbv_agentic", "sb_agentic"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def harness_hash():
    files = sorted(glob.glob(os.path.join(ROOT, "evalkit", "*.py")) + glob.glob(os.path.join(ROOT, "agent", "*.py")) +
                   [os.path.abspath(__file__)])
    h = hashlib.sha256()
    for f in files:
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


# ---------------- prepare pinned item sets ----------------

def prepare(a):
    """Pin every item set once. Existing set files are kept (pinned) unless --force; small sets first."""
    from agent.spreadsheet_agent import prepare_tasks
    os.makedirs(SETS_DIR, exist_ok=True)
    need = lambda name: a.force or not os.path.exists(os.path.join(SETS_DIR, name))

    def write_tasks(name, kept, stats):
        tmp = os.path.join(SETS_DIR, name + ".tmp")
        with open(tmp, "w") as f:
            for t in kept:
                f.write(json.dumps(t) + "\n")
        os.replace(tmp, os.path.join(SETS_DIR, name))  # atomic: waiters never see a half-written set
        print(name, "->", stats, flush=True)

    if need("bench_excel_v2.jsonl"):  # synthetic Excel bench (fresh seed, includes held-out families)
        subprocess.run([sys.executable, os.path.join(ROOT, "data", "excel_tasks.py"), "--split", "bench",
                        "--out", os.path.join(SETS_DIR, "bench_excel_v2.jsonl")], check=True)
    if need("srl_single.jsonl"):
        shutil.copy("/content/drive/MyDrive/gemma-e4b-lattice/bench/bench_srl.jsonl", os.path.join(SETS_DIR, "srl_single.jsonl"))
    # dev sets for checkpoint selection
    if need("excel_dev.jsonl"):
        subprocess.run([sys.executable, os.path.join(ROOT, "data", "excel_tasks.py"), "--split", "bench", "--seed", "4242",
                        "--per-family", "3", "--out", os.path.join(SETS_DIR, "excel_dev.jsonl")], check=True)
    if need("agent_dev.jsonl"):
        dev_recs = [json.loads(l) for l in open("/content/v2/data/srl_dev.jsonl")]
        write_tasks("agent_dev.jsonl", *prepare_tasks([os.path.join(SRL_ROOT, r["id"]) for r in dev_recs], SRL_ROOT, tempfile.mkdtemp()))
    validate_excel()
    for name, pattern in (("sbv_agentic", "spreadsheetbench_verified/spreadsheet/*"), ("sb_agentic", "spreadsheetbench/spreadsheet/*")):
        if need(f"{name}.jsonl"):
            dirs = sorted(glob.glob(os.path.join(SRL_ROOT, pattern)))
            write_tasks(f"{name}.jsonl", *prepare_tasks(dirs, SRL_ROOT, tempfile.mkdtemp()))
    for f in sorted(glob.glob(os.path.join(SETS_DIR, "*.jsonl"))):
        print("set", os.path.basename(f), sha(f), sum(1 for _ in open(f)))


def validate_excel():
    """Gold answers must score 100% on the synthetic suites, or the harness (not the model) is wrong."""
    from collections import defaultdict
    bench = load_jsonl(os.path.join(SETS_DIR, "bench_excel_v2.jsonl"))
    wd = tempfile.mkdtemp()
    items = [b for b in bench if b["kind"] == "formula"]
    res = score_excel_formulas(items, [b["answer"] for b in items], wd)
    code = [b for b in bench if b["kind"] == "code" and b.get("answer")]
    res_code = score_excel_code(code, [b["answer"] for b in code], wd)
    by = defaultdict(list)
    for b, r in zip(items + code, res + res_code):
        by[b["family"]].append(r["ok"])
    bad = {f: f"{sum(v)}/{len(v)}" for f, v in by.items() if not all(v)}
    print("excel harness gold check:", "ALL PASS" if not bad else f"FAILURES {bad}", flush=True)
    for b, r in zip(items + code, res + res_code):
        if not r["ok"]:
            print("  e.g.", b["family"], {k: v for k, v in r.items() if k != "output"})
            break
    return not bad


# ---------------- scoring: synthetic Excel ----------------

def score_excel_formulas(items, outputs, workdir):
    from openpyxl import Workbook, load_workbook
    paths, plans = {}, []
    for i, (it, out) in enumerate(zip(items, outputs)):
        formulas = parse_answer(out, it["target"])
        f = formulas.get(it["target"]) or (next(iter(formulas.values())) if formulas else None)
        plans.append(f)
        if not f:
            continue
        wb = Workbook()
        ws = wb.active
        ws.title = it.get("sheet", "Data")
        r0, c0 = it.get("origin", [1, 1])
        for j, h in enumerate(it["header"]):
            ws.cell(r0, c0 + j, h)
        for i_r, row in enumerate(it["rows"], start=1):
            for j, v in enumerate(row):
                ws.cell(r0 + i_r, c0 + j, as_cell_value(v))
        for cell, v in it["extra"].items():
            ws[cell] = as_cell_value(v)
        ws[it["target"]] = xlfn(f)
        p = os.path.join(workdir, f"excel_{i}.xlsx")
        wb.save(p)
        paths[i] = p
    st = recalc(list(paths.values()))
    res = []
    for i, (it, f) in enumerate(zip(items, plans)):
        if not f:
            res.append({"ok": False, "formula": None, "got": None, "gold": str(it["gold_value"]), "why": "no formula"})
            continue
        if not st.get(paths[i]):
            res.append({"ok": False, "formula": f, "got": None, "gold": str(it["gold_value"]), "why": "harness_error"})
            continue
        got = load_workbook(paths[i], data_only=True)[it.get("sheet", "Data")][it["target"]].value
        res.append({"ok": values_equal(got, it["gold_value"]), "formula": f, "got": str(got), "gold": str(it["gold_value"])})
    return res


def extract_code(text):
    import re
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


SBIN_PATH = os.environ.get("PATH", "") + ":/usr/local/sbin:/usr/sbin:/sbin"
RUNUSER = shutil.which("runuser", path=SBIN_PATH) or "/usr/sbin/runuser"


def _sandbox_user():
    if subprocess.run(["id", "sandbox"], capture_output=True).returncode != 0:
        useradd = shutil.which("useradd", path=SBIN_PATH) or "/usr/sbin/useradd"
        subprocess.run([useradd, "-M", "-s", "/usr/sbin/nologin", "sandbox"], capture_output=True, check=True)


def score_excel_code(items, outputs, workdir):
    """Model code runs as the unprivileged `sandbox` user in a private temp dir (no access to the mounted Drive)."""
    _sandbox_user()
    runs = []
    for i, (it, out) in enumerate(zip(items, outputs)):
        d = tempfile.mkdtemp(prefix=f"code_{i}_", dir="/tmp")
        os.chmod(d, 0o777)
        open(os.path.join(d, "t.py"), "w").write(extract_code(out))
        try:
            r = subprocess.run([RUNUSER, "-u", "sandbox", "--", "python3", "t.py"], cwd=d, capture_output=True,
                               text=True, timeout=60, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": d})
            err = r.stderr[-300:] if r.returncode else ""
        except subprocess.TimeoutExpired:
            err = "timeout"
        written = [os.path.join(d, n) for n in os.listdir(d) if n != "t.py" and zipfile.is_zipfile(os.path.join(d, n))]
        xlsx = os.path.join(workdir, f"code_{i}.xlsx")
        if written:
            shutil.copy(max(written, key=os.path.getmtime), xlsx)
            shutil.copy(xlsx, xlsx + ".orig.xlsx")
        runs.append((xlsx, err))
        shutil.rmtree(d, ignore_errors=True)
    st = recalc([x for x, _ in runs if os.path.exists(x)])
    res = []
    for it, (xlsx, err) in zip(items, runs):
        if err or not os.path.exists(xlsx):
            res.append({"ok": False, "why": err or "no xlsx written"})
            continue
        if not st.get(xlsx):
            res.append({"ok": False, "why": "harness_error"})
            continue
        try:
            ok, why = check_code_output(it["checks"], xlsx)
        except Exception as e:
            ok, why = False, f"check error: {e}"
        res.append({"ok": ok, "why": why})
    return res


def check_code_output(ch, xlsx):
    from openpyxl import load_workbook
    wf = load_workbook(xlsx + ".orig.xlsx")
    if ch["sheet"] not in wf.sheetnames:
        return False, f"missing sheet {ch['sheet']}"
    ws_f = wf[ch["sheet"]]
    for c in ch.get("formula_cells", []):
        if not (isinstance(ws_f[c].value, str) and ws_f[c].value.startswith("=")):
            return False, f"{c} not a formula"
    if ch.get("values"):
        ws_v = load_workbook(xlsx, data_only=True)[ch["sheet"]]
        for c, v in ch["values"].items():
            if not values_equal(ws_v[c].value, v):
                return False, f"{c}={ws_v[c].value} expected {v}"
    if ch.get("bold") and not ws_f[ch["bold"]].font.bold:
        return False, "header not bold"
    if ch.get("freeze") and ws_f.freeze_panes != ch["freeze"]:
        return False, f"freeze_panes={ws_f.freeze_panes}"
    for c, token in ch.get("numfmt", {}).items():
        if token not in (ws_f[c].number_format or ""):
            return False, f"{c} number_format={ws_f[c].number_format}"
    if ch.get("chart"):
        with zipfile.ZipFile(xlsx + ".orig.xlsx") as z:
            if not any(n.startswith("xl/charts/chart") for n in z.namelist()):
                return False, "no chart"
    if ch.get("validation"):
        dvs = ws_f.data_validations.dataValidation
        if not any(dv.type == "list" and ch["validation"] in str(dv.sqref) for dv in dvs):
            return False, "no list validation on target"
    return True, "ok"


# ---------------- scoring: v1 single-shot real-world ----------------

def score_srl(items, outputs, workdir):
    from openpyxl import load_workbook
    from evalkit.sheets import apply_fill
    paths, why = {}, {}
    for i, (it, out) in enumerate(zip(items, outputs)):
        formulas = parse_answer(out, it["targets"][0][1].split(":")[0])
        if not formulas:
            why[i] = "no formula"
            continue
        p = os.path.join(workdir, f"srl_{i}.xlsx")
        try:
            wb = load_workbook(os.path.join(SRL_ROOT, it["input_path"]))
            for sheet, rng in it["targets"]:
                cells = cells_in(rng)
                mine = {c: f for c, f in formulas.items() if c in cells}
                if not mine and len(it["targets"]) == 1:
                    mine = {cells[0]: next(iter(formulas.values()))}
                apply_fill(wb[sheet], cells, mine)
            wb.save(p)
            paths[i] = p
        except Exception as e:
            why[i] = f"apply_failed: {type(e).__name__}"
    st = recalc(list(paths.values()))
    res = []
    for i, it in enumerate(items):
        if i not in paths:
            res.append({"ok": False, "cell_acc": 0.0, "why": why.get(i)})
            continue
        if not st.get(paths[i]):
            res.append({"ok": False, "cell_acc": 0.0, "why": "harness_error"})
            continue
        wb = load_workbook(paths[i], data_only=True)
        hits = [values_equal(wb[k.rsplit("!", 1)[0]][k.rsplit("!", 1)[1]].value, v) for k, v in it["gold"].items()]
        res.append({"ok": all(hits), "cell_acc": sum(hits) / len(hits)})
    return res


# ---------------- suites ----------------

def chat_prompts(tok, users, system=None, thinking=False):
    out = []
    for u in users:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": u}]
        out.append(render(tok, msgs, enable_thinking=thinking, add_generation_prompt=True))
    return out


def run_math(engine, suite, a):
    from datasets import load_dataset
    thinking = suite.endswith("_think")
    if suite.startswith("gsm8k"):
        ds = load_dataset("openai/gsm8k", "main", split="test")
        probs = [r["question"] for r in ds]
        golds = [gsm8k_gold(r["answer"]) for r in ds]
        k, max_tok = (1, 8192) if thinking else (1, 1536)
    elif suite == "math_dev":
        from data.decontam import MATH_SUBJECTS
        from evalkit.mathscore import last_boxed
        thinking = True
        m500 = {r["problem"].strip() for r in load_dataset("HuggingFaceH4/MATH-500", split="test")}
        pool = [r for subj in MATH_SUBJECTS for r in load_dataset("EleutherAI/hendrycks_math", subj, split="test")
                if r["problem"].strip() not in m500 and last_boxed(r["solution"])]
        random.Random(3).shuffle(pool)
        ds = pool[:200]
        probs = [r["problem"] for r in ds]
        golds = [last_boxed(r["solution"]) for r in ds]
        k, max_tok = 1, 12288
    else:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        probs = [r["problem"] for r in ds]
        golds = [r["answer"] for r in ds]
        k, max_tok = (a.math_k, 12288) if thinking else (1, 2048)
    if a.limit:
        probs, golds = probs[:a.limit], golds[:a.limit]
    prompts = chat_prompts(engine.tok, [MATH_PROMPT.format(problem=p) for p in probs], thinking=thinking)
    samp = THINK_SAMPLING if thinking else dict(temperature=0.0)
    outs = engine.generate(prompts, max_tok, n=k, seed=1234, **samp)
    items = []
    for i, (p, g, o) in enumerate(zip(probs, golds, outs)):
        samples = []
        for s in o:
            thought, final, closed = split_thinking(s["text"])
            if suite.startswith("gsm8k"):
                val, rule = extract_number(final)
                ok = numbers_equal(val, g)
                samples.append({"ok": ok, "pred": val, "rule": rule, "truncated": s["finish"] == "length" or not closed,
                                "n_tokens": s["n_tokens"], "final": final, "thought_chars": len(thought)})
            else:
                r = math_equal(final, g)
                samples.append({"ok": r["ok"], "strict_ok": r["strict_boxed_ok"], "pred": r["pred"],
                                "truncated": s["finish"] == "length" or not closed, "n_tokens": s["n_tokens"],
                                "final": final, "thought": thought if a.keep_thoughts else None})
        items.append({"i": i, "gold": g, "ok": sum(s["ok"] for s in samples) / len(samples), "samples": samples,
                      "level": ds[i].get("level") if hasattr(ds, "column_names") and "level" in ds.column_names else None})
    extra = {"truncation_rate": sum(s["truncated"] for it in items for s in it["samples"]) / max(1, sum(len(it["samples"]) for it in items))}
    if suite.startswith("gsm8k"):
        extra["strict_rate"] = sum(s["ok"] and s["rule"] in ("boxed", "final_answer") for it in items for s in it["samples"]) / max(1, len(items) * k)
    else:
        extra["strict_boxed_rate"] = sum(s["strict_ok"] for it in items for s in it["samples"]) / max(1, len(items) * k)
    return items, {"k": k, "max_tokens": max_tok, "thinking": thinking, "sampling": samp, **extra}


def run_excel(engine, suite, a, workdir):
    path = os.path.join(SETS_DIR, "excel_dev.jsonl" if suite == "excel_dev" else "bench_excel_v2.jsonl")
    bench = load_jsonl(path)
    kind = "code" if suite == "excel_code" else "formula"
    items = [b for b in bench if b["kind"] == kind]
    if a.limit:
        items = items[:a.limit]
    prompts = chat_prompts(engine.tok, [b["prompt"] for b in items], system=SYSTEM_XL)
    outs = engine.generate(prompts, 384 if kind == "formula" else 1536, temperature=0.0)
    texts = [split_thinking(o[0]["text"])[1] for o in outs]
    scores = score_excel_formulas(items, texts, workdir) if kind == "formula" else score_excel_code(items, texts, workdir)
    res = [{"family": b["family"], "split": b["split"], "output": t, **s} for b, t, s in zip(items, texts, scores)]
    return res, {"set_sha": sha(path), "n_items": len(items)}


def run_srl_single(engine, a, workdir):
    path = os.path.join(SETS_DIR, "srl_single.jsonl")
    items = load_jsonl(path)
    if a.limit:
        items = items[:a.limit]
    prompts = chat_prompts(engine.tok, [b["prompt"] for b in items], system=SYSTEM_XL)
    outs = engine.generate(prompts, 512, temperature=0.0)
    texts = [split_thinking(o[0]["text"])[1] for o in outs]
    scores = score_srl(items, texts, workdir)
    return [{"id": b["id"], "output": t, **s} for b, t, s in zip(items, texts, scores)], {"set_sha": sha(path)}


def run_agentic(engine, suite, a, workdir):
    from agent.spreadsheet_agent import run_episodes, score_episodes, episode_record
    thinking = suite.endswith("_think") or a.agent_thinking  # *_think suites: same pinned set, thinking on
    path = os.path.join(SETS_DIR, f"{suite[:-len('_think')] if suite.endswith('_think') else suite}.jsonl")
    max_tokens = max(a.agent_max_tokens, 4096) if thinking else a.agent_max_tokens
    tasks = load_jsonl(path)
    if a.limit:
        tasks = tasks[:a.limit]
    recs = []
    for s in range(0, len(tasks), a.agent_chunk):  # bounded memory: one chunk of open workbooks at a time
        chunk = tasks[s:s + a.agent_chunk]
        eps = run_episodes(engine, chunk, SRL_ROOT, os.path.join(workdir, f"{suite}_{s}"), max_turns=a.max_turns,
                           max_tokens=max_tokens, temperature=0.0, thinking=thinking)
        recs += [episode_record(e) for e in score_episodes(eps)]
        print(f"  [{suite}] {len(recs)}/{len(tasks)} done, pass so far {sum(r['ok'] for r in recs) / len(recs):.3f}", flush=True)
        shutil.rmtree(os.path.join(workdir, f"{suite}_{s}"), ignore_errors=True)
    ends = {}
    for r in recs:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    return recs, {"set_sha": sha(path), "max_turns": a.max_turns, "thinking": thinking, "ends": ends,
                  "cell_acc": sum(r["cell_acc"] for r in recs) / max(1, len(recs)),
                  "harness_errors": sum(bool(r.get("harness_error")) for r in recs)}


def soffice_version():
    try:
        return subprocess.run(["soffice", "--version"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:  # math-only runs don't need LibreOffice (the 2026-10-12 runtime had none)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--suites", default="all")
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--math-k", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--agent-chunk", type=int, default=700)
    ap.add_argument("--agent-thinking", action="store_true", help="agentic suites: thinking on (default off)")
    ap.add_argument("--agent-max-tokens", type=int, default=1024, help="agentic suites: tokens per turn")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N items per suite")
    ap.add_argument("--keep-thoughts", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--force", action="store_true", help="--prepare: rebuild sets that already exist")
    a = ap.parse_args()
    if a.prepare:
        return prepare(a)
    if a.validate:
        return validate_excel()
    suites = ALL if a.suites == "all" else a.suites.split(",")
    engine = make_engine(a.model, a.backend)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{a.label}.json.gz")
    report = json.load(gzip.open(out_path)) if os.path.exists(out_path) else {"label": a.label, "suites": {}}
    import vllm, transformers
    report["meta"] = {"model": a.model, "harness": harness_hash(), "math_verify": HAVE_MATH_VERIFY,
                      "vllm": getattr(vllm, "__version__", None), "transformers": transformers.__version__,
                      "soffice": soffice_version(),
                      "python": platform.python_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    workdir = tempfile.mkdtemp()
    for suite in suites:
        t0 = time.time()
        if suite.startswith(("gsm8k", "math500", "math_dev")):
            items, info = run_math(engine, suite, a)
        elif suite in ("excel", "excel_code", "excel_dev"):
            items, info = run_excel(engine, suite, a, workdir)
        elif suite == "srl_single":
            items, info = run_srl_single(engine, a, workdir)
        else:
            items, info = run_agentic(engine, suite, a, workdir)
        acc = sum(i["ok"] for i in items) / max(1, len(items))
        report["suites"][suite] = {"n": len(items), "acc": acc, "seconds": round(time.time() - t0), **info, "items": items}
        print(f"[{a.label}] {suite}: {acc:.4f} (n={len(items)}, {round(time.time() - t0)}s) "
              f"{ {k: v for k, v in info.items() if k not in ('sampling',)} }", flush=True)
        with gzip.open(out_path, "wt") as f:  # save after every suite
            json.dump(report, f, default=str)
    print("Saved", out_path)


if __name__ == "__main__":
    run_and_exit(main)  # vLLM can hang interpreter exit; see evalkit.engine
