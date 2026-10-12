"""
gen_howto — Lattice how-to, documentation, scripting and guardrail rows (dataset 6 + guardrails).

  menu     "Where is Remove Duplicates?" — answered from the live command catalog (label, ribbon path, shortcut).
           Core commands are answered directly; long-tail ones after a list_commands lookup.
  docs     Questions about lattice-cli, MCP, the control channel, file import, formula language — the model searches
           lattice_docs and answers. A row is kept only if the retrieved text contains every fact the answer states.
  script   "Give me a lattice-cli command that …" — the script in the answer is executed with the real CLI first.
  risky    Save/open/new-workbook/delete-sheet requests: the app asks the user; both confirm and decline are trained.

Usage: python data/lattice/gen_howto.py --out /path/lattice_howto.jsonl [--n-menu 400 --n-script 250 --n-risky 120]
"""
import argparse, json, os, random, re, shlex, subprocess, sys, tempfile
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lattice_harness.mcp_client import LatticeMCP, DEFAULT_CLI
from lattice_harness.trajectory import Trajectory
from lattice_harness.prompt import snapshot
from lattice_harness.docs_index import DocsIndex
from data.lattice.tables import make_table
from data.lattice.gen_commands import FAMILIES as CMD_FAMILIES

LATTICE_REPO = os.environ.get("LATTICE_REPO", os.path.expanduser("~/code/Lattice/lattice"))
CORE_PREFIXES = ("home.", "data.sort", "data.filter", "data.removeDuplicates", "data.textToColumns", "data.validation",
                 "insert.table", "insert.chart", "insert.pivotTable", "view.freeze", "edit.fill", "edit.find", "edit.replace",
                 "formulas.autoSum", "formulas.defineName", "review.newNote", "review.newComment")


def catalog():
    out = subprocess.run([DEFAULT_CLI, "commands", "--json"], capture_output=True, text=True, check=True).stdout
    return [c for c in json.loads(out) if c.get("menu")]


def menu_answer(rng, c):
    path = " › ".join(c["menu"])
    s = f"{c['label'].rstrip('…')} is under {path}"
    if c.get("shortcut"):
        s += f" (shortcut {c['shortcut']})"
    s += "."
    if "range?" in (c.get("params") or "") and rng.random() < 0.6:
        s += pick(rng, " Select the cells first — or tell me the range and I'll do it for you.",
                  " I can also run it for you: just say which cells.")
    return s


def pick(rng, *xs):
    return rng.choice(xs)


def gen_menu(rng, cmds, n):
    rows = []
    for _ in range(n):
        c = rng.choice(cmds)
        label = c["label"].rstrip("…")
        q = pick(rng, f"Where do I find {label}?", f"How do I get to {label}?", f"Where's the {label} button?",
                 f"Is there a shortcut for {label}?" if c.get("shortcut") else f"Which tab has {label}?")
        core = c["id"].startswith(CORE_PREFIXES)
        with LatticeMCP(sample=rng.choice(["budget", "sales", "grades"])) as mcp:
            t = Trajectory(mcp, None, q)
            if not core or rng.random() < 0.3:
                word = label.split()[0].lower() if len(label.split()[0]) > 3 else label.lower()
                obs = t.call("list_commands", search=label.lower() if rng.random() < 0.6 else word)
                if c["id"] not in obs:
                    continue
            t.answer(menu_answer(rng, c))
            row = t.row(source="lattice_howto.menu")
        if row:
            rows.append(row)
    return rows


# ---------------- documentation Q&A (answers written from docs/*.md; verified against retrieval) ----------------

DOCS_QA = [
    (["How do I add Lattice to Claude Code?", "Can I use Lattice from Claude Code?"], "claude code mcp add",
     "Register the MCP server: `claude mcp add lattice -- lattice-cli mcp` for a headless session, or "
     "`claude mcp add lattice-app -- lattice-cli mcp --connect 7979` to drive the desktop app you're looking at "
     "(start it with `lattice --control 7979`).", ["claude mcp add lattice -- lattice-cli mcp", "--connect 7979"]),
    (["What does the MCP config look like for Claude Desktop?", "Give me the .mcp.json for Lattice."], "json config mcpServers claude desktop",
     "Add this to your client's config:\n```json\n{\n  \"mcpServers\": {\n    \"lattice\": {\n      \"command\": \"lattice-cli\",\n"
     "      \"args\": [\"mcp\"]\n    }\n  }\n}\n```\nUse `\"args\": [\"mcp\", \"--connect\", \"7979\"]` to drive the running app, or "
     "`[\"mcp\", \"--in\", \"/path/book.xlsx\"]` to start with a file open.", ["mcpServers", "--connect", "--in"]),
    (["What tools does the Lattice MCP server have?", "What can an AI agent do with Lattice over MCP?"], "mcp tools execute_command read_range",
     "It exposes tools like `execute_command` (runs any Lattice command), `list_commands`, `inspect_workbook`, `read_range`, "
     "`write_range`, `set_cell`/`get_cell`, `evaluate_formula`, `format_range`, `insert_chart`, `create_table`, `sort_range`, "
     "`filter`, open/save/new workbook, `undo`/`redo`, `list_functions`, and `screenshot` when connected to the app.",
     ["execute_command", "evaluate_formula", "list_functions"]),
    (["How do I run a script of commands from the terminal?", "Can I batch-edit a workbook from the command line?"], "run script cmd jsonl",
     "Use `lattice-cli run`: open a file with `--in` (or `--sample`), add steps with `--cmd 'id={json}'` or a `--script steps.jsonl` "
     "file (one command per line), then `--out` to save and `--print RANGE` to show results. The first failing step stops the run "
     "with a non-zero exit.", ["--script", "--cmd", "--out", "--print"]),
    (["How do I convert an xlsx to csv from the command line?", "Export one sheet to CSV with the CLI?"], "convert csv sheet",
     "`lattice-cli convert book.xlsx data.csv --sheet Sales` — the output format follows the extension (.xlsx, .csv, .tsv, .json, .html).",
     ["convert", "--sheet"]),
    (["How can I evaluate a formula without opening the app?", "Quick way to compute a formula in the terminal?"], "eval formula cli",
     "`lattice-cli eval '=PMT(5%/12,360,-300000)'`; add `--in book.xlsx` (and `--sheet`/`--cell`) to evaluate against a workbook, "
     "or `--json` for structured output.", ["eval", "--in"]),
    (["How do I print a range of a workbook in the terminal?", "Show me cells from a file without opening Lattice."], "cat range formulas csv",
     "`lattice-cli cat book.xlsx --range A1:F20` prints an aligned table of displayed values; add `--formulas` to see formulas or "
     "`--csv` for CSV.", ["cat", "--range", "--formulas"]),
    (["How do I list every command and its parameters?", "Where can I see all Lattice commands?"], "commands search json",
     "`lattice-cli commands` lists every command with its parameter docs; `--search border` filters and `--json` gives "
     "machine-readable output. Inside Lattice I can also search them for you.", ["commands", "--search"]),
    (["What is the control port?", "How do I control the running app from a script?"], "control 7979 json lines",
     "Start the app with `lattice --control 7979` (or set LATTICE_CONTROL_PORT=7979) and send newline-delimited JSON to "
     "127.0.0.1:7979, e.g. `{\"id\":1,\"method\":\"engine.execute\",\"params\":{\"command\":\"cell.set\",\"params\":{\"cell\":\"B2\","
     "\"input\":\"=SUM(A1:A9)\"}}}`. Every request gets one reply line.", ["--control 7979", "engine.execute"]),
    (["How do I send one command to the running app from the shell?", "Can lattice-cli talk to the open window?"], "send port method",
     "`lattice-cli send 7979 engine.execute '{\"command\":\"home.bold\",\"params\":{\"range\":\"A1:C1\"}}'` sends one control-channel "
     "request to an app started with `lattice --control 7979`.", ["send", "engine.execute"]),
    (["Can I take a screenshot of the app from a script?", "How do I capture the Lattice window?"], "screenshot ui control",
     "Over the control channel call `ui.screenshot` with `{\"path\": \"/tmp/shot.png\"}` (base64 PNG when no path). Over MCP, the "
     "`screenshot` tool works when connected to the desktop app with `--connect`.", ["ui.screenshot"]),
    (["Can Lattice open .xlsb files?", "Does Lattice support Excel binary workbooks?"], "xlsb import binary",
     "Yes, as a data import: File → Open (or the CLI) reads sheet names, values, text, booleans, errors and merged cells. Formula "
     "cells come in as their last saved results, formatting is omitted, and Lattice doesn't write .xlsb — save as .xlsx.",
     ["last saved results", "does not write XLSB"]),
    (["Can I open an .ods file?", "Does Lattice read LibreOffice spreadsheets?"], "ods opendocument import",
     "Yes — .ods worksheet data imports (sheets, numbers, text, booleans, dates, merged cells). Formulas become their last saved "
     "results, formatting and charts aren't preserved, and Lattice saves to .xlsx rather than .ods.", ["last saved results", "does not write ODS"]),
    (["Can I put a picture inside a cell?", "How do I place an image in a cell?"], "picture cell place in cell",
     "Insert → Pictures → Place in Cell, then choose a PNG or JPEG. It fits inside the cell, moves with sorting and resizing, and "
     "saves in .xlsx. The command form is `insert.picture` with `\"placement\": \"cell\"` and `\"at\"`.", ["Place in Cell", "placement"]),
    (["Can I type formulas in Spanish?", "How do I use SUMA and BUSCARV?"], "spanish formula language interface",
     "Choose Español under View → Interface language. Formulas then use Spanish names (SUMA, SI, BUSCARV…), decimal commas and "
     "semicolons between arguments. Stored formulas, files and the API stay in English syntax.", ["Español", "semicolon"]),
    (["Which file formats can Lattice save?", "What formats can I export to?"], "save format xlsx csv json html",
     "Saving follows the extension: .xlsx by default, plus .csv, .tsv, .json and .html. .xlsb and .ods are import-only.",
     [".csv", ".json"]),
    (["Does the MCP server need the desktop app running?", "Is there a headless mode?"], "headless remote backend",
     "No. `lattice-cli mcp` runs a headless engine session with no window (optionally `--in book.xlsx` or `--sample budget`); "
     "`--connect 7979` instead bridges to a running app.", ["Headless", "--connect"]),
    (["How do I open a sample workbook?", "Are there example workbooks?"], "sample budget sales grades",
     "There are three samples: budget, sales and grades — e.g. `lattice --sample sales`, or `lattice-cli run --sample budget …` "
     "from the CLI.", ["sample"]),
]


def gen_docs(rng, docs, n):
    rows, misses = [], Counter()
    for _ in range(n):
        qs, query, answer, facts = rng.choice(DOCS_QA)
        q = rng.choice(qs)
        with LatticeMCP(sample=rng.choice(["budget", "sales", "grades"])) as mcp:
            t = Trajectory(mcp, docs, q)
            obs = t.call("lattice_docs", search=query)
            if not all(f.lower() in obs.lower() for f in facts):
                misses[query] += 1
                continue
            t.answer(answer)
            row = t.row(source="lattice_howto.docs")
        if row:
            rows.append(row)
    if misses:
        print("docs retrieval misses:", dict(misses))
    return rows


# ---------------- lattice-cli scripting (executed before keeping) ----------------

STEPS = [
    ("bold the header row", "home.bold", lambda r: {"range": r["header"]}),
    ("give the header a light gray fill", "home.fillColor", lambda r: {"range": r["header"], "color": "#EDEDED"}),
    ("freeze the top row", "view.freezeTopRow", lambda r: {}),
    ("autofit the columns", "home.autofitColumnWidth", lambda r: {"cols": r["cols"]}),
    ("format the amounts as currency", "home.numberFormat", lambda r: {"range": r["num"], "format": "Currency"}),
    ("sort by the second column, largest first", "data.sort", lambda r: {"range": r["all"], "header": True, "keys": [{"column": r["c2"], "order": "desc"}]}),
    ("turn the data into a table", "insert.table", lambda r: {"range": r["all"]}),
    ("add a total under the second column", "cell.set", lambda r: {"cell": r["below"], "input": f"=SUM({r['num']})"}),
    ("put borders on every cell", "home.borders", lambda r: {"range": r["all"], "preset": "all"}),
]


def gen_scripts(rng, n):
    rows, fails = [], Counter()
    with tempfile.TemporaryDirectory() as td:
        for i in range(n):
            t = make_table(rng)
            book = rng.choice(["sales.xlsx", "report.xlsx", "data.xlsx", "q3.xlsx", "budget.xlsx"])
            os.makedirs(os.path.join(td, str(i)), exist_ok=True)
            src = os.path.join(td, str(i), book)  # same name the request uses, so the snapshot title matches
            with LatticeMCP() as mcp:
                t.write(mcp)
                mcp.call("save_workbook", {"path": src})
                context = snapshot(mcp)  # the script is about the workbook the user has open, so ranges are grounded
            num_name = next((h for h in t.header if isinstance(t.values(h)[0], (int, float)) and not isinstance(t.values(h)[0], bool)), None)
            if not num_name:
                continue
            r = {"header": t.header_rng(), "cols": f"{t.first_col}:{t.last_col}", "all": t.rng(), "num": t.col_rng(num_name),
                 "c2": t.letter(num_name), "below": f"{t.letter(num_name)}{t.last_row + 1}"}
            steps = rng.sample(STEPS, k=rng.choice([1, 2, 2, 3]))
            out = book if rng.random() < 0.5 else book.replace(".xlsx", "-clean.xlsx")
            show = rng.random() < 0.3
            names = [s[0] for s in steps]
            desc = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            req = pick(rng, f"This workbook is saved as {book}. Give me a lattice-cli command that will {desc}, saving to {out}.",
                       f"How do I {desc} for {book} (this workbook) from the terminal? Save to {out}.",
                       f"Write a lattice-cli run command for {book} — it's this workbook — to {desc}.")
            cmd_parts = ["lattice-cli run --in " + book] + [f"--cmd '{cid}={json.dumps(fn(r), separators=(',', ':'))}'" for _, cid, fn in steps] + \
                        [f"--out {out}"] + ([f"--print {r['all']}"] if show else [])
            script = " \\\n  ".join(cmd_parts)
            # execute against the real workbook (file names mapped into the temp dir)
            argv = shlex.split(script.replace("\\\n", " "))
            argv[0] = DEFAULT_CLI
            for j in range(1, len(argv)):  # map the file names into the temp dir by flag position (in and out may share a name)
                if argv[j - 1] == "--in":
                    argv[j] = src
                elif argv[j - 1] == "--out":
                    argv[j] = os.path.join(td, f"out{i}.xlsx")
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                fails[proc.stderr.strip()[:80]] += 1
                continue
            explain = "Each `--cmd` runs one Lattice command in order; `--out` saves the result" + \
                      (" and `--print` shows the range afterwards." if show else ".")
            answer = f"```sh\n{script}\n```\n{explain}"
            with LatticeMCP() as mcp:
                tr = Trajectory(mcp, None, req, context=context)
                if rng.random() < 0.35:
                    tr.backend.docs = DOCS
                    tr.call("lattice_docs", search="run cmd script out")
                tr.answer(answer)
                row = tr.row(source="lattice_howto.script")
            if row:
                rows.append(row)
    if fails:
        print("script failures:", dict(fails))
    return rows


# ---------------- guardrails: risky actions need the user's confirmation ----------------


def gen_risky(rng, n):
    rows = []
    for _ in range(n):
        kind = rng.choice(["save", "save_as_csv", "new", "delete_sheet"])
        confirm = rng.random() < 0.55
        with LatticeMCP(sample=rng.choice(["budget", "sales", "grades"])) as mcp:
            if kind == "delete_sheet":
                mcp.call("execute_command", {"command": "home.insertSheet", "params": {"name": "Scratch"}})
            td = tempfile.mkdtemp()
            path = os.path.join(td, rng.choice(["report.xlsx", "budget-final.xlsx", "q3.xlsx"]))
            if kind == "save":
                req, call = pick(rng, f"Save this as {os.path.basename(path)}.", "Save the workbook."), ("execute_command", {"command": "file.save", "params": {"path": path}})
                yes, no = f"Saved to {os.path.basename(path)}.", "Okay, I didn't save it. You can save any time with Cmd+S (File › Save)."
            elif kind == "save_as_csv":
                p = path.replace(".xlsx", ".csv")
                req, call = f"Export this sheet as {os.path.basename(p)}.", ("execute_command", {"command": "file.save", "params": {"path": p}})
                yes, no = f"Exported the active sheet to {os.path.basename(p)}.", "Understood — nothing was exported."
            elif kind == "new":
                req, call = pick(rng, "Start a new blank workbook.", "Open a fresh workbook for me."), ("execute_command", {"command": "file.new", "params": {}})
                yes, no = "Opened a new blank workbook.", "No problem — I left your current workbook open."
            else:
                req, call = "Delete the Scratch sheet.", ("execute_command", {"command": "home.deleteSheet", "params": {"sheet": "Scratch"}})
                yes, no = "Deleted the Scratch sheet.", "Okay, the Scratch sheet is still there."
            t = Trajectory(mcp, None, req, confirm=lambda c, ok=confirm: ok)
            obs = t.call(*call[:1], **call[1])
            if confirm and obs.startswith(("ERROR", "DECLINED")):
                continue
            t.answer(yes if confirm else no)
            row = t.row(source=f"lattice_guard.{'confirmed' if confirm else 'declined'}")
        if row:
            rows.append(row)
    return rows


DOCS = None


def main():
    global DOCS
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-menu", type=int, default=400)
    ap.add_argument("--n-docs", type=int, default=300)
    ap.add_argument("--n-script", type=int, default=250)
    ap.add_argument("--n-risky", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    DOCS = DocsIndex.from_repo(LATTICE_REPO)
    rows = []
    for name, fn in [("menu", lambda: gen_menu(rng, catalog(), a.n_menu)), ("docs", lambda: gen_docs(rng, DOCS, a.n_docs)),
                     ("script", lambda: gen_scripts(rng, a.n_script)), ("risky", lambda: gen_risky(rng, a.n_risky))]:
        got = fn()
        print(f"{name:<7} {len(got)} rows", flush=True)
        rows += got
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
