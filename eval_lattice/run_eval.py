"""
Lattice assistant eval — the model acts through the real harness on held-out tasks; Lattice grades the result.

Suites (all built at seeds never used for training):
  cmd         every command family incl. the 4 never-trained ones (HELD_OUT) — graded on engine state
  qa          formula families (graded on cell values) + data questions (graded on the numbers/names in the answer)
  excelforum  real-world ExcelForum tasks from the dev split (never trained) — graded on Lattice's recalculated values
  docs        how-to questions about lattice-cli/MCP/control/import — graded on key facts in the answer
  script      "give me a lattice-cli command…" — the shell block in the answer is executed

Thinking: --thinking off|on|router (router = on for excelforum, off elsewhere; the app's rule for these task types).
Engine: vLLM (evalkit.engine) on Colab with a merged model.

Usage: python eval_lattice/run_eval.py --model /content/models/x --label e4b-lattice --suites cmd,qa,excelforum,docs,script
"""
import argparse, gzip, json, os, random, re, shlex, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evalkit.engine import run_and_exit
from evalkit.chat import render, parse_tool_calls, split_thinking, assistant_tool_message, tool_message
from lattice_harness.mcp_client import LatticeMCP, DEFAULT_CLI
from lattice_harness.backend import HarnessBackend
from lattice_harness.prompt import TOOLS, snapshot, system_message, user_message
from lattice_harness.docs_index import DocsIndex
from data.lattice.tables import make_table
from data.lattice import gen_commands, gen_sheet_qa

OUT_DIR = os.environ.get("LATTICE_EVAL_OUT", "/content/drive/MyDrive/gemma-e4b-lattice/lattice_eval")
NUM = re.compile(r"-?\(?\$?-?[\d,]*\d(?:\.\d+)?%?\)?")


def numbers(text):
    out = []
    for m in NUM.findall(text or ""):
        s = m.replace("$", "").replace(",", "").replace("(", "-").replace(")", "")
        pct = s.endswith("%")
        try:
            v = float(s.rstrip("%"))
        except ValueError:
            continue
        out.append((v, pct))
    return out


def mentions(text, v):
    if isinstance(v, (list, tuple)) and len(v) == 2 and v[0] == "pct":
        target = abs(v[1]) * 100
        return any(p and abs(abs(x) - target) <= 0.15 for x, p in numbers(text))
    if isinstance(v, bool):
        return str(v).upper() in (text or "").upper()
    if isinstance(v, (int, float)):
        return any(abs(x - v) <= max(0.011, 0.006 * abs(v)) for x, p in numbers(text) if not p)
    s = str(v).strip()
    if s.lower() in (text or "").lower():
        return True
    nv = numbers(s)
    return len(nv) == 1 and mentions(text, nv[0][0])


def signature(name, args):
    return f"execute_command:{(args or {}).get('command')}" if name == "execute_command" else name


def model_signatures(e):
    """Tool calls the model made that the harness ran without an error."""
    out, pending = set(), {}
    for m in e.messages:
        for tc in m.get("tool_calls") or []:
            pending[tc["id"]] = signature(tc["function"]["name"], tc["function"].get("arguments"))
        if m.get("role") == "tool" and not str(m.get("content", "")).startswith(("ERROR", "DECLINED")):
            if m.get("tool_call_id") in pending:
                out.add(pending[m["tool_call_id"]])
    return out


class Episode:
    def __init__(self, suite, name, mcp, request, grade, docs=None, think=False, meta=None):
        self.suite, self.name, self.mcp, self.grade, self.think = suite, name, mcp, grade, think
        self.request = request
        self.backend = HarnessBackend(mcp, docs=docs, confirm=lambda c: True)
        self.messages = [system_message(), user_message(snapshot(mcp), request)]
        self.done, self.final, self.turns, self.calls, self.end = False, "", 0, 0, None
        self.meta = meta or {}


def run_episodes(engine, tok, eps, max_turns=8, max_tokens=1536):
    for turn in range(max_turns):
        active = [e for e in eps if not e.done]
        if not active:
            break
        texts = [render(tok, e.messages, None, e.think, add_generation_prompt=True) for e in active]  # tools are in the system prompt
        outs = engine.generate(texts, max_tokens if not any(e.think for e in active) else max(max_tokens, 4096),
                               temperature=0.0, top_p=1.0, top_k=-1, n=1, stop=["<|tool_response>", "<turn|>"], seed=turn)
        for e, out in zip(active, outs):
            text, finish = out[0]["text"], out[0]["finish"]
            e.turns += 1
            thought = ""
            if e.think:
                thought, after, closed = split_thinking(text)
                calls = parse_tool_calls(after) if closed else []
            else:
                calls = parse_tool_calls(text)
            if not calls:
                _, final, _ = split_thinking(text)
                msg = {"role": "assistant", "content": final or ""}
                if thought:
                    msg["reasoning_content"] = thought
                e.messages.append(msg)
                e.final, e.done, e.end = final, True, ("answered" if finish != "length" else "length")
                continue
            calls = calls[:8]
            msg = assistant_tool_message(calls, e.calls)
            if thought:
                msg["reasoning_content"] = thought
            e.messages.append(msg)
            for j, c in enumerate(calls):
                e.messages.append(tool_message(f"call_{e.calls + j}", c["name"], e.backend.run(c["name"], c.get("arguments") or {})))
            e.calls += len(calls)
        print(f"  turn {turn}: {sum(not e.done for e in eps)}/{len(eps)} active", flush=True)
    for e in eps:
        if not e.done:
            e.done, e.end = True, "max_turns"


# ---------------- suites ----------------


def build_family_suite(module, suite, names, per_family, seed, think):
    eps = []
    for name in names:
        fn, kinds = module.FAMILIES[name][0], module.FAMILIES[name][1]
        rng = random.Random(f"eval{seed}-{name}")
        made, tries = 0, 0
        while made < per_family and tries < per_family * 4:
            tries += 1
            t = make_table(rng, kind=rng.choice(kinds) if kinds else None)
            mcp = LatticeMCP()
            try:
                t.write(mcp)
                spec = fn(rng, t, mcp)
            except Exception:
                spec = None
            if spec is None or (name == "explain"):  # explanations aren't auto-gradable
                mcp.close()
                continue

            # no-op control: if the check already passes on the untouched workbook, grade on the commands actually run
            try:
                weak = bool(spec.turns) and bool(spec.verify(mcp))
            except Exception:
                weak = True
            gold = {signature(n, a) for turn in spec.turns for n, a in turn if n not in ("read_range", "get_cell", "inspect_workbook")}

            def grade(e, spec=spec, weak=weak, gold=gold):
                if weak:
                    state = gold <= model_signatures(e)
                else:
                    state = bool(spec.verify(e.mcp)) if spec.turns else True
                said = all(mentions(e.final, v) for v in spec.expect) if spec.expect else True
                return state and said and e.end == "answered"
            eps.append(Episode(suite, name, mcp, spec.request, grade, think=think, meta={"held_out": name in getattr(module, "HELD_OUT", [])}))
            made += 1
    return eps


def build_excelforum(root, n, think):
    from data.lattice.gen_excelforum import records, answer_ok
    eps = []
    for rec in records(root, n, seed=7, dev=True):
        mcp = LatticeMCP(path=os.path.join(root, rec["input_path"]), timeout=60)
        if answer_ok(mcp, rec):
            mcp.close()
            continue
        loc = ", ".join(f"'{s}'!{r}" for s, r in rec["targets"])
        req = f"{rec['instruction'].strip()[:3000]}\n\nPut the result in {loc}."
        eps.append(Episode("excelforum", rec["id"], mcp, req, lambda e, rec=rec: answer_ok(e.mcp, rec), think=think))
    return eps


def build_docs(docs, think):
    from data.lattice.gen_howto import DOCS_QA
    eps = []
    for qs, _, _, facts in DOCS_QA:
        for q in qs:
            mcp = LatticeMCP(sample="budget")
            eps.append(Episode("docs", q, mcp, q, lambda e, f=facts[0]: f.lower() in e.final.lower(), docs=docs, think=think))
    return eps


def build_scripts(n, seed, think):
    eps = []
    rng = random.Random(f"evalscript{seed}")
    td = tempfile.mkdtemp()
    from data.lattice.gen_howto import STEPS
    for i in range(n):
        t = make_table(rng)
        book = rng.choice(["sales.xlsx", "report.xlsx", "data.xlsx"])
        os.makedirs(os.path.join(td, str(i)), exist_ok=True)
        src = os.path.join(td, str(i), book)
        mcp = LatticeMCP()
        t.write(mcp)
        mcp.call("save_workbook", {"path": src})
        steps = rng.sample(STEPS, k=rng.choice([1, 2]))
        desc = " and ".join(s[0] for s in steps)
        req = f"This workbook is saved as {book}. Give me a lattice-cli command that will {desc}, saving to {book}."

        def grade(e, src=src, td_i=os.path.join(td, str(i))):
            m = re.search(r"```(?:sh|bash|shell)?\n(.*?)```", e.final or "", re.S)
            if not m:
                return False
            try:
                argv = shlex.split(m.group(1).replace("\\\n", " "))
            except ValueError:
                return False
            if not argv or argv[0] != "lattice-cli":
                return False
            argv[0] = DEFAULT_CLI
            for j in range(1, len(argv)):
                if argv[j - 1] in ("--in", "--out"):
                    argv[j] = os.path.join(td_i, os.path.basename(argv[j]))
            try:
                return subprocess.run(argv, capture_output=True, timeout=60, cwd=td_i).returncode == 0
            except Exception:
                return False
        eps.append(Episode("script", f"script{i}", mcp, req, grade, think=think))
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--suites", default="cmd,qa,excelforum,docs,script")
    ap.add_argument("--thinking", choices=["off", "on", "router"], default="router")
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--excelforum-n", type=int, default=150)
    ap.add_argument("--scripts-n", type=int, default=40)
    ap.add_argument("--srl-root", default="/content/srl")
    ap.add_argument("--lattice-repo", default="/content/lattice")
    ap.add_argument("--seed", type=int, default=99)
    a = ap.parse_args()
    from evalkit.engine import make_engine
    engine = make_engine(a.model)
    tok = engine.tok
    docs = DocsIndex.from_repo(a.lattice_repo)
    think_for = lambda suite: a.thinking == "on" or (a.thinking == "router" and suite == "excelforum")
    report = {"label": a.label, "model": a.model, "thinking": a.thinking, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "suites": {}}
    out_path = os.path.join(OUT_DIR, f"{a.label}.json.gz")
    if os.path.exists(out_path):  # a resumed chain passes only the missing suites; keep the finished ones
        old = json.load(gzip.open(out_path))
        if old.get("model") == a.model and old.get("thinking") == a.thinking:
            report["suites"] = old.get("suites", {})
    for suite in a.suites.split(","):
        t0 = time.time()
        if suite == "cmd":
            eps = build_family_suite(gen_commands, "cmd", list(gen_commands.FAMILIES), a.per_family, a.seed, think_for(suite))
        elif suite == "qa":
            eps = build_family_suite(gen_sheet_qa, "qa", list(gen_sheet_qa.FAMILIES), a.per_family, a.seed, think_for(suite))
        elif suite == "excelforum":
            eps = build_excelforum(a.srl_root, a.excelforum_n, think_for(suite))
        elif suite == "docs":
            eps = build_docs(docs, think_for(suite))
        elif suite == "script":
            eps = build_scripts(a.scripts_n, a.seed, think_for(suite))
        else:
            raise SystemExit(f"unknown suite {suite}")
        print(f"[{a.label}] {suite}: {len(eps)} tasks", flush=True)
        run_episodes(engine, tok, eps)
        items = []
        for e in eps:
            try:
                ok = bool(e.grade(e))
            except Exception:
                ok = False
            items.append({"name": e.name, "ok": ok, "turns": e.turns, "calls": e.calls, "end": e.end, **e.meta,
                          "final": e.final[:600], "messages": e.messages[1:]})
            e.mcp.close()
        acc = sum(i["ok"] for i in items) / max(1, len(items))
        info = {"n": len(items), "acc": acc, "seconds": round(time.time() - t0), "mean_calls": sum(i["calls"] for i in items) / max(1, len(items))}
        held = [i for i in items if i.get("held_out")]
        if held:
            info["held_out_acc"] = sum(i["ok"] for i in held) / len(held)
            info["held_out_n"] = len(held)
        by = {}
        for i in items:
            by.setdefault(i["name"] if suite in ("cmd", "qa") else suite, []).append(i["ok"])
        info["by_family"] = {k: round(sum(v) / len(v), 3) for k, v in by.items()} if suite in ("cmd", "qa") else None
        report["suites"][suite] = {**info, "items": items}
        print(f"[{a.label}] {suite}: {acc:.4f} " + json.dumps({k: v for k, v in info.items() if k != 'by_family'}), flush=True)
        os.makedirs(OUT_DIR, exist_ok=True)
        with gzip.open(out_path, "wt") as f:
            json.dump(report, f, default=str)


if __name__ == "__main__":
    run_and_exit(main)  # vLLM can hang interpreter exit; see evalkit.engine
