"""
Lattice assistant eval through the end-user harness.

The tasks, sizes, seeds and graders are run_eval.py's (imported, not copied). The model runs through the agent that
ships in the app (crates/assistant/examples/bench.rs: the prompt, the tool-call parser, the thinking router and the
llama-server sidecar), so the numbers are what a user gets. Lattice grades the workbook the run saved; the tool calls
come from the transcript the agent recorded.

Build the bridge once, from the lattice repo:
    cargo build --release -p lattice-assistant --example bench
Run with the lattice-cli that matches it (LATTICE_CLI, default ~/code/Lattice/lattice/target/release/lattice-cli):

Usage:
    python eval_lattice/run_end_user.py --model X.gguf --label e4b-enduser \
        --bench path/to/examples/bench --llama-server path/to/llama-server [--gpu-layers 99] [--threads 4]

Output: benchmarks/end_user/<label>.json (summary and per-item results). Per-item transcripts stay in --work.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lattice_harness.mcp_client import LatticeMCP, DEFAULT_CLI
from data.lattice import gen_commands, gen_sheet_qa
from eval_lattice import run_eval as ev

SUITES = ["cmd", "qa", "excelforum", "docs", "script"]
WORKBOOK_SUITES = {"cmd", "qa", "excelforum"}  # graded on the saved workbook; docs and script are graded on the answer
PROXY = os.path.join(ROOT, "eval_lattice", "opencode_lattice_mcp.py")
RETRY_ENDS = {"provider_error", "timeout"}  # not counted as an answer: retried on --resume, and graded as failures


def build(suite, a):
    """Same suites, sizes and seeds as run_eval.main() (its defaults)."""
    if suite == "cmd":
        return ev.build_family_suite(gen_commands, "cmd", list(gen_commands.FAMILIES), a.per_family, a.seed, False)
    if suite == "qa":
        return ev.build_family_suite(gen_sheet_qa, "qa", list(gen_sheet_qa.FAMILIES), a.per_family, a.seed, False)
    if suite == "excelforum":
        return ev.build_excelforum(a.srl_root, a.excelforum_n, False)
    if suite == "docs":
        return ev.build_docs(None, False)
    if suite == "script":
        return ev.build_scripts(a.scripts_n, a.seed, False)
    raise SystemExit(f"unknown suite {suite}")


def write_jobs(suite, eps, work):
    """Save each task's starting workbook (what the model sees) and write one bench job per task."""
    jobs_path = os.path.join(work, f"{suite}.jobs.jsonl")
    with open(jobs_path, "w") as f:
        for i, e in enumerate(eps):
            start = os.path.join(work, f"{suite}-{i:03d}-in.xlsx")
            ok, res = e.mcp.call("save_workbook", {"path": start})
            if not ok:
                print(f"  warning: could not save the starting workbook for {suite}/{i:03d}: {res}", flush=True)
            job = {"id": f"{suite}/{i:03d}", "request": e.request, "open": start if ok else None,
                   "save": os.path.join(work, f"{suite}-{i:03d}-out.xlsx")}
            f.write(json.dumps(job) + "\n")
    return jobs_path


def run_bench(a, jobs_path, out_path):
    cmd = [a.bench, "--model", a.model, "--jobs", jobs_path, "--out", out_path, "--resume",
           "--threads", str(a.threads), "--gpu-layers", str(a.gpu_layers)]
    if a.llama_server:
        cmd += ["--server", a.llama_server]
    subprocess.run(cmd, check=True)


def bench_prompts(a, jobs_path):
    """The system and user text the app would send for each job (same workbook snapshot, same instructions)."""
    prompts_path = jobs_path.replace(".jobs.jsonl", ".prompts.jsonl")
    subprocess.run([a.bench, "--prompt-only", "--jobs", jobs_path, "--out", prompts_path], check=True)
    with open(prompts_path) as f:
        return {d["id"]: d for d in map(json.loads, filter(str.strip, f))}


def opencode_row(jid, prompt, start, save, suite_dir, i, a):
    """One job through `opencode run`: the Lattice tools come from the MCP proxy, the instructions from the agent."""
    return _opencode_row(jid, prompt, start, save, suite_dir, i, a)


def _opencode_row(jid, prompt, start, save, suite_dir, i, a):
    """One job through `opencode run`: the Lattice tools come from the MCP proxy, the instructions from the agent."""
    workdir = os.path.join(suite_dir, "dirs", f"{i:03d}")  # empty: the workbook files live outside it
    os.makedirs(workdir, exist_ok=True)
    trace = os.path.join(suite_dir, "traces", f"{i:03d}.jsonl")
    os.makedirs(os.path.dirname(trace), exist_ok=True)
    if os.path.exists(trace):
        os.remove(trace)
    cfg = {"$schema": "https://opencode.ai/config.json",
           "mcp": {"lattice": {"type": "local", "enabled": True,
                               "command": ["python3", PROXY, "--cli", a.cli, "--in", start, "--out", save, "--log", trace]}},
           "agent": {"lattice": {"mode": "primary", "description": "Lattice assistant", "prompt": prompt["system"]}}}
    with open(os.path.join(workdir, "opencode.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    env = dict(os.environ)
    t0 = time.time()
    events, rc, err = [], None, None
    for attempt in range(a.attempts):
        events, rc, err = [], None, None
        p = subprocess.run(["perl", "-e", f"alarm {a.timeout}; exec @ARGV", "opencode", "run", "--dir", workdir, "--agent", "lattice",
                            "-m", a.opencode_model, "--format", "json", prompt["user"]],
                           capture_output=True, text=True, env=env)
        rc = p.returncode
        for line in p.stdout.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(ev)
            if ev.get("type") == "error":
                err = ev.get("error", {}).get("data", {}).get("message") or ev.get("error", {}).get("name", "error")
        if rc == 0 and err is None:
            break
        if rc == 142:  # the alarm: a stuck session, not worth retrying
            break
    secs = time.time() - t0

    msgs, final, steps, tok_in, tok_out, builtin = [], "", 0, 0, 0, 0
    n = 0
    for ev in events:
        part = ev.get("part", {})
        if ev.get("type") == "step_start":
            steps += 1
        elif ev.get("type") == "step_finish":
            tok_in += part.get("tokens", {}).get("input", 0)
            tok_out += part.get("tokens", {}).get("output", 0)
        elif ev.get("type") == "text":
            final = part.get("text", final)
        elif ev.get("type") == "tool_use":
            raw = part.get("tool", "")
            name = raw[len("lattice_"):] if raw.startswith("lattice_") else raw
            builtin += 0 if raw.startswith("lattice_") else 1
            state = part.get("state", {})
            call_id = part.get("callID", f"call_{n}")
            n += 1
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": state.get("input", {})}}]})
            if state.get("status") == "completed":
                content = state.get("output", "")
            else:
                content = "ERROR: " + str(state.get("error", state.get("status", "failed")))
            msgs.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": content})

    if rc == 142:
        end = "timeout"
    elif rc != 0 or err is not None:
        end = "provider_error"
    elif final:
        end = "answered"
    else:
        end = "no_answer"
    return {"id": jid, "final": final, "end": end, "error": err, "setup_error": None, "save_error": None,
            "warnings": [], "thinking": False, "turns": steps, "calls": n, "builtin_calls": builtin,
            "messages": msgs, "tokens_in": tok_in, "tokens_out": tok_out, "seconds": secs, "harness": "opencode"}


def run_opencode(a, suite, eps, work, jobs_path, out_path):
    """Runs every job through opencode, a.parallel at a time, appending each finished row to out_path."""
    prompts = bench_prompts(a, jobs_path)
    suite_dir = os.path.join(work, suite)
    done = set()
    if os.path.exists(out_path):
        done = {jid for jid, r in load_results(out_path).items() if r["end"] not in RETRY_ENDS}
    lock = threading.Lock()
    todo = []
    for i in range(len(eps)):
        jid = f"{suite}/{i:03d}"
        if jid not in done:
            todo.append((jid, i))
    print(f"  {len(todo)} to run ({len(done)} already done)", flush=True)

    def work_one(item):
        jid, i = item
        start = os.path.join(work, f"{suite}-{i:03d}-in.xlsx")
        save = os.path.join(work, f"{suite}-{i:03d}-out.xlsx")
        row = opencode_row(jid, prompts[jid], start, save, suite_dir, i, a)
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  [{suite}] {jid} {row['end']} {row['calls']} calls {row['seconds']:.1f}s", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        list(pool.map(work_one, todo))


def load_results(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[d["id"]] = d
    return out


def grade_suite(suite, eps, results, work):
    items = []
    for i, e in enumerate(eps):
        jid = f"{suite}/{i:03d}"
        r = results.get(jid)
        ok, mcp = False, None
        if r is None:
            end, calls, turns, final, msgs = "missing", 0, 0, "", []
        else:
            end, calls, turns, final, msgs = r["end"], r["calls"], r["turns"], r["final"], r["messages"]
            out_wb = r["save_error"] is None and os.path.join(work, f"{suite}-{i:03d}-out.xlsx")
            if suite in WORKBOOK_SUITES and out_wb and os.path.exists(out_wb):
                mcp = LatticeMCP(path=out_wb, timeout=60)
            shim = SimpleNamespace(messages=msgs, final=final, end=end, mcp=mcp, meta=e.meta, name=e.name)
            try:
                ok = bool(e.grade(shim)) and end not in RETRY_ENDS
            except Exception:
                ok = False
            if mcp is not None:
                mcp.close()
        tool_msgs = [m for m in (r or {}).get("messages", []) if m.get("role") == "tool"]
        item = {"name": e.name, "ok": ok, "turns": turns, "calls": calls, "end": end,
                "thinking": bool((r or {}).get("thinking")), "errors": sum(str(m.get("content", "")).startswith("ERROR") for m in tool_msgs),
                "unknown_tool": sum("unknown tool" in str(m.get("content", "")) for m in tool_msgs),
                "warnings": (r or {}).get("warnings", []), "seconds": round((r or {}).get("seconds", 0), 2),
                "builtin_calls": (r or {}).get("builtin_calls", 0),
                **e.meta, "final": final[:600]}
        items.append(item)
    return items


def summarise(suite, items):
    acc = sum(i["ok"] for i in items) / max(1, len(items))
    info = {"n": len(items), "acc": acc, "mean_calls": sum(i["calls"] for i in items) / max(1, len(items)),
            "mean_seconds": sum(i["seconds"] for i in items) / max(1, len(items)),
            "unknown_tool_items": sum(i["unknown_tool"] > 0 for i in items),
            "thinking_items": sum(i["thinking"] for i in items),
            "builtin_items": sum(i.get("builtin_calls", 0) > 0 for i in items),
            "provider_errors": sum(i["end"] in RETRY_ENDS for i in items)}
    held = [i for i in items if i.get("held_out")]
    if held:
        info["held_out_acc"] = sum(i["ok"] for i in held) / len(held)
        info["held_out_n"] = len(held)
    if suite in ("cmd", "qa"):
        by = {}
        for i in items:
            by.setdefault(i["name"], []).append(i["ok"])
        info["by_family"] = {k: round(sum(v) / len(v), 3) for k, v in by.items()}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", choices=["bench", "opencode"], default="bench",
                    help="bench: the app's agent loop on a GGUF; opencode: opencode run with the Lattice MCP tools")
    ap.add_argument("--model", default="", help="GGUF file for --harness bench")
    ap.add_argument("--opencode-model", default="", help="provider/model for --harness opencode")
    ap.add_argument("--label", required=True)
    ap.add_argument("--bench", required=True, help="the built examples/bench binary")
    ap.add_argument("--cli", default=DEFAULT_CLI, help="lattice-cli for the MCP proxy (opencode harness)")
    ap.add_argument("--parallel", type=int, default=4, help="opencode jobs at once")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per opencode attempt before it counts as a timeout")
    ap.add_argument("--attempts", type=int, default=3, help="tries per job after provider errors")
    ap.add_argument("--llama-server", default="", help="llama-server (default: the bench's own default)")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--excelforum-n", type=int, default=150)
    ap.add_argument("--scripts-n", type=int, default=40)
    ap.add_argument("--srl-root", default="/Users/outcome/data/lattice-train/srl")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "lattice-end-user"))
    a = ap.parse_args()

    work = os.path.join(a.work, a.label)
    os.makedirs(work, exist_ok=True)
    out_dir = os.path.join(ROOT, "benchmarks", "end_user")
    os.makedirs(out_dir, exist_ok=True)
    if a.harness == "bench" and not a.model:
        raise SystemExit("--model is required for --harness bench")
    if a.harness == "opencode" and not a.opencode_model:
        raise SystemExit("--opencode-model is required for --harness opencode")
    model_name = os.path.basename(a.model) if a.harness == "bench" else a.opencode_model
    harness_name = "end-user (crates/assistant, examples/bench)" if a.harness == "bench" else "opencode run + Lattice MCP proxy"
    report = {"label": a.label, "model": model_name, "harness": harness_name,
              "lattice_cli": DEFAULT_CLI, "thinking": "router (chat entry point, crates/assistant/src/router.rs)",
              "time": time.strftime("%Y-%m-%d %H:%M:%S"), "suites": {}}
    report_path = os.path.join(out_dir, f"{a.label}.json")
    if os.path.exists(report_path):  # keep the suites an earlier run finished; this run replaces only the ones it runs
        with open(report_path) as f:
            report["suites"] = json.load(f).get("suites", {})
    for suite in a.suites.split(","):
        t0 = time.time()
        eps = build(suite, a)
        print(f"[{a.label}] {suite}: {len(eps)} tasks", flush=True)
        jobs_path = write_jobs(suite, eps, work)
        out_path = os.path.join(work, f"{suite}.results.jsonl")
        if a.harness == "bench":
            run_bench(a, jobs_path, out_path)
        else:
            run_opencode(a, suite, eps, work, jobs_path, out_path)
        items = grade_suite(suite, eps, load_results(out_path), work)
        for e in eps:
            if e.mcp is not None:
                e.mcp.close()
        info = summarise(suite, items)
        info["seconds"] = round(time.time() - t0)
        report["suites"][suite] = {**info, "items": items}
        print(f"[{a.label}] {suite}: {info['acc']:.4f} of {info['n']} "
              f"(unknown-tool items {info['unknown_tool_items']}, mean calls {info['mean_calls']:.2f})", flush=True)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1, default=str)
    print(f"report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
