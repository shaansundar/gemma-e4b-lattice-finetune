"""
stdio MCP proxy for the opencode benchmark (eval_lattice/run_end_user.py --harness opencode).

It runs `lattice-cli mcp` on a starting workbook and gives the model only the 15 tools the in-app harness exposes
(crates/assistant/src/prompt.rs, TOOL_NAMES). Any other name is refused with the harness's own error text. Every call is
appended to a JSONL trace, and the workbook is saved to --out after each call that can change it, so the grader reads
the same file however the session ends.
"""
import argparse, json, subprocess, sys, threading

TOOLS = {
    "inspect_workbook", "read_range", "get_cell", "set_cell", "write_range", "evaluate_formula", "format_range",
    "sort_range", "filter", "create_table", "insert_chart", "execute_command", "list_commands", "list_functions",
    "lattice_docs",
}
READ_ONLY = {"inspect_workbook", "read_range", "get_cell", "evaluate_formula", "list_commands", "list_functions", "lattice_docs"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()

    child = subprocess.Popen([a.cli, "mcp", "--in", a.inp], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=1)
    write_lock = threading.Lock()
    state = {"methods": {}, "calls": {}, "saves": {}, "n": 0}
    done_saving = threading.Event()
    log = open(a.log, "a")

    def to_client(msg):
        with write_lock:
            sys.stdout.write(json.dumps(msg) + "\n")
            sys.stdout.flush()

    def to_child(msg):
        with write_lock:
            child.stdin.write(json.dumps(msg) + "\n")
            child.stdin.flush()

    def save(reason):
        state["n"] += 1
        sid = f"save-{state['n']}"
        state["saves"][sid] = reason
        to_child({"jsonrpc": "2.0", "id": sid, "method": "tools/call",
                  "params": {"name": "save_workbook", "arguments": {"path": a.out}}})

    def child_reader():
        for line in child.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = msg.get("id")
            if mid in state["saves"]:
                state["saves"].pop(mid)
                if not state["saves"]:
                    done_saving.set()
                continue
            if mid in state["calls"]:
                name, args = state["calls"].pop(mid)
                result = msg.get("result", {})
                text = "".join(c.get("text", "") for c in result.get("content", []))
                is_error = bool(result.get("isError")) or "error" in msg
                if "error" in msg:
                    text = msg["error"].get("message", "error")
                log.write(json.dumps({"name": name, "arguments": args, "isError": is_error, "text": text}) + "\n")
                log.flush()
                if name not in READ_ONLY:
                    save(name)
            elif state["methods"].get(mid) == "tools/list" and "result" in msg:
                msg["result"]["tools"] = [t for t in msg["result"].get("tools", []) if t.get("name") in TOOLS]
            state["methods"].pop(mid, None)
            to_client(msg)

    threading.Thread(target=child_reader, daemon=True).start()

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, mid = msg.get("method"), msg.get("id")
        if method == "tools/call" and mid is not None:
            params = msg.get("params", {})
            name, args = params.get("name", ""), params.get("arguments", {})
            if name not in TOOLS:
                text = f"ERROR: unknown tool `{name}`"
                log.write(json.dumps({"name": name, "arguments": args, "isError": True, "text": text}) + "\n")
                log.flush()
                to_client({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": True}})
                continue
            state["calls"][mid] = (name, args)
        if mid is not None and method:
            state["methods"][mid] = method
        to_child(msg)

    # The client closed stdin: make sure the workbook on disk is the final state, then stop the engine.
    save("exit")
    done_saving.wait(timeout=60)
    try:
        child.stdin.close()
        child.wait(timeout=10)
    except Exception:
        child.kill()


if __name__ == "__main__":
    main()
