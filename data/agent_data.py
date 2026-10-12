"""
agent_data — agentic training trajectories in Gemma-4 native tool-call format (rows: messages + tools).

  --mode oracle    Scripted trajectories from Spreadsheet-RL ExcelForum train records with known gold formulas
                   (build_srl --records-out). v2.1 varies the route per task (seeded by task id) so the model doesn't
                   learn one rigid pattern: list_sheets first or not, a narrow (formula columns) or wide (header + data)
                   read, reads of every other sheet the gold formulas reference, then one of three write styles
                   (formula + fill_formula, write_range with explicit per-cell formulas, write_cell per cell), and a
                   short or full recalculate check. Tool outputs come from the real environment and a trajectory is kept
                   only if its final workbook matches target.xlsx.
  --mode values    Data-movement tasks (copy / rearrange / extract): answer cells in target.xlsx hold literal values and
                   every one of them appears verbatim in the input workbook. Trajectory: read the source cells, write the
                   values with write_range, check, summarise. Verified against target.xlsx like the oracle.
  --mode selfplay  A model runs the agent on ExcelForum train tasks (sampled, --temperature). Successful episodes that
                   ended with an answer, wrote at least one cell, and whose untouched input does not already pass
                   (no-op control) are kept: rejection sampling / expert iteration. Up to --per-task trajectories per task
                   with distinct tool sequences, shortest first.
Dev tasks (data/splits.is_dev) and near-duplicates of SpreadsheetBench instructions are excluded in every mode.
"""
import argparse, glob, hashlib, json, os, random, re, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.spreadsheet_agent import (TOOLS, SYSTEM_AGENT, WorkbookEnv, task_prompt, load_task_dir, run_episodes,
                                     score_episodes, _check_wb)
from evalkit.chat import assistant_tool_message, tool_message
from evalkit.sheets import cells_in, recalc, unxlfn, resolve_sheet
from data.splits import is_dev
from data.decontam import Decontaminator

REF = re.compile(r"(?:(?:'([^']+)'|([A-Za-z0-9_\.]+))!)?\$?([A-Z]{1,3})\$?(\d+)(?::\$?([A-Z]{1,3})\$?(\d+))?")
SUMMARIES = ["Done: {s}.", "The answer cells are filled: {s}.", "Completed. {s}.", "{s}. The results check out after recalculation."]


def spreadsheetbench_dec(root):
    d = Decontaminator()
    for pat in ("spreadsheetbench/spreadsheet/*/instruction.json", "spreadsheetbench_verified/spreadsheet/*/instruction.json"):
        for f in glob.glob(os.path.join(root, pat)):
            d.add(json.load(open(f)).get("instruction", ""), "spreadsheetbench")
    return d


def task_rng(task_id, salt=""):
    return random.Random(int(hashlib.md5(f"{salt}{task_id}".encode()).hexdigest()[:8], 16))


def parse_answer_lines(answer):
    """build_srl answer text -> ({cell: formula}, {first_cell: fill_range})."""
    formulas, fills = {}, {}
    for line in answer.splitlines():
        m = re.match(r"^([A-Z]{1,3}\d+): (=.*)$", line)
        if m:
            formulas[m.group(1)] = m.group(2)
        m = re.match(r"^Fill ([A-Z]{1,3}\d+) to [A-Z]{1,3}\d+ \(range ([A-Z]{1,3}\d+:[A-Z]{1,3}\d+)\)\.$", line)
        if m:
            fills[m.group(1)] = m.group(2)
    return formulas, fills


def context_range(env, sheet, formulas, target_rng):
    """Region worth reading first: header row + columns referenced by the gold formulas (same sheet) + target."""
    from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries
    c1, r1, c2, r2 = range_boundaries(target_rng)
    cols, rows = {c1, c2}, {r1}
    for f in formulas:
        for m in REF.finditer(f):
            if (m.group(1) or m.group(2)) not in (None, sheet):
                continue
            cols.add(column_index_from_string(m.group(3)))
            rows.add(int(m.group(4)))
    cmin, cmax = min(cols), min(max(cols), min(cols) + 14)
    rmin = 1
    rmax = min(max(rows) + 6, rmin + 24)
    return f"{get_column_letter(cmin)}{rmin}:{get_column_letter(cmax)}{rmax}"


def wide_range(env, sheet, target_rng):
    """Header + up to 40 rows of the sheet's used columns, shifted right if needed so the target columns are visible."""
    from openpyxl.utils import get_column_letter, range_boundaries
    ws = env.wb[resolve_sheet(env.wb, sheet)]
    _, _, c2, _ = range_boundaries(target_rng)
    cmax = max(ws.max_column or 1, c2)
    cmin = 1 if cmax <= 15 else max(1, c2 - 14)
    return f"{get_column_letter(cmin)}1:{get_column_letter(min(cmax, cmin + 14))}{min(max(ws.max_row or 1, 2), 40)}"


def other_sheet_ranges(env, sheet, formulas):
    """[(sheet, range)] on other sheets referenced by the gold formulas: header row through the referenced rows."""
    from openpyxl.utils import column_index_from_string, get_column_letter
    box = {}
    for f in formulas:
        for m in REF.finditer(f):
            sh = m.group(1) or m.group(2)
            name = resolve_sheet(env.wb, sh) if sh else None
            if not name or name == resolve_sheet(env.wb, sheet):
                continue
            ca = column_index_from_string(m.group(3))
            cb = column_index_from_string(m.group(5)) if m.group(5) else ca
            ra, rb = int(m.group(4)), int(m.group(6)) if m.group(6) else int(m.group(4))
            b = box.setdefault(name, [ca, ra, cb, rb])
            box[name] = [min(b[0], ca, cb), min(b[1], ra, rb), max(b[2], ca, cb), max(b[3], ra, rb)]
    return [(n, f"{get_column_letter(c1)}1:{get_column_letter(min(c2, c1 + 14))}{min(max(r2, 2), 40)}")
            for n, (c1, r1, c2, r2) in box.items()][:3]


def explicit_formulas(rng_cells, mine, fills):
    """Every target cell's formula (explicit or translated from its fill source), or None if any cell has none."""
    from openpyxl.formula.translate import Translator
    out = {}
    for c in rng_cells:
        if c in mine:
            out[c] = unxlfn(mine[c])
            continue
        src = next((s for s, fr in fills.items() if s in mine and c in cells_in(fr)), None)
        if src is None:
            return None
        out[c] = Translator(unxlfn(mine[src]), origin=src).translate_formula(c)
    return out


def grid_of(rng, values):
    from openpyxl.utils import get_column_letter, range_boundaries
    c1, r1, c2, r2 = range_boundaries(rng)
    return [[values[f"{get_column_letter(c)}{r}"] for c in range(c1, c2 + 1)] for r in range(r1, r2 + 1)]


class Recorder:
    """Appends a real tool call + the environment's real response to the trajectory."""

    def __init__(self, env, msgs):
        self.env, self.msgs, self.k = env, msgs, 0

    def __call__(self, name, **args):
        self.msgs.append(assistant_tool_message([{"name": name, "arguments": args}], self.k))
        self.msgs.append(tool_message(f"call_{self.k}", name, self.env.execute({"name": name, "arguments": args})))
        self.k += 1


def oracle_one(args):
    rec, root, workdir = args
    try:
        rng_ = task_rng(rec["id"])
        env = WorkbookEnv(os.path.join(root, rec["input_path"]), workdir)
        msgs = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": task_prompt(rec, env)}]
        call = Recorder(env, msgs)
        formulas, fills = parse_answer_lines(rec["answer"])
        if len(env.wb.sheetnames) > 1 or rng_.random() < 0.3:
            call("list_sheets")
        summary, routes = [], []
        for sheet, rng in rec["targets"]:
            cells = cells_in(rng)
            mine = {c: f for c, f in formulas.items() if c in cells}
            if not mine:
                return None
            read = "wide" if rng_.random() < 0.5 else "narrow"
            call("read_range", sheet=sheet, range=wide_range(env, sheet, rng) if read == "wide"
                 else context_range(env, sheet, list(mine.values()), rng))
            for osh, orng in other_sheet_ranges(env, sheet, list(mine.values())):
                call("read_range", sheet=osh, range=orng)
            explicit = explicit_formulas(cells, mine, fills) if len(cells) <= 30 else None
            styles = ["fill"] if any(s in mine for s in fills) and len(cells) > 1 else []
            if explicit and len(cells) > 1:
                styles.append("range")
            if explicit and len(cells) <= 6:
                styles.append("cells")
            style = rng_.choice(styles) if styles else "given"
            if style == "range":
                call("write_range", sheet=sheet, start_cell=cells[0], values=grid_of(rng, explicit))
            elif style == "cells":
                for c in cells:
                    call("write_cell", sheet=sheet, cell=c, value=explicit[c])
            else:
                for c, f in mine.items():
                    call("write_cell", sheet=sheet, cell=c, value=unxlfn(f))
                for src, fr in fills.items():
                    if src in mine and len(cells) > 1:
                        call("fill_formula", sheet=sheet, source_cell=src, target_range=fr)
            head = cells[: min(len(cells), 8)]
            check = rng if (len(cells) <= 40 and rng_.random() < 0.5) else f"{head[0]}:{head[-1]}"
            call("recalculate", sheet=sheet, range=check)
            first = next(iter(mine))
            summary.append(f"'{sheet}'!{rng} uses {unxlfn(mine[first])}" + (f" filled from {first}" if len(cells) > 1 else ""))
            routes.append(f"{read}/{style}")
        msgs.append({"role": "assistant", "content": rng_.choice(SUMMARIES).format(s="; ".join(summary))})
        p = env.save_final()
        st = recalc([p])
        if not st.get(p) or not all(_check_wb(p, rec["gold"])):
            return None
        return {"messages": msgs, "tools": TOOLS, "enable_thinking": False, "source": "agent_oracle",
                "task_id": rec["id"], "route": ",".join(routes)}
    except Exception:
        return None


def oracle(a):
    recs = [json.loads(l) for l in open(a.records)]
    recs = [r for r in recs if not is_dev(r["id"])]
    random.Random(0).shuffle(recs)
    recs = recs[: a.n]
    wd = tempfile.mkdtemp()
    jobs = [(r, a.root, os.path.join(wd, f"o{k}")) for k, r in enumerate(recs)]
    with ThreadPoolExecutor(12) as ex:
        rows = [r for r in ex.map(oracle_one, jobs) if r]
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    routes = {}
    for r in rows:
        for x in r["route"].split(","):
            routes[x] = routes.get(x, 0) + 1
    print(f"oracle: kept {len(rows)}/{len(recs)} verified trajectories -> {a.out}; routes {routes}")


def _task_pool(a, dec):
    tasks = []
    for d in sorted(glob.glob(os.path.join(a.root, "excelforum/*/*"))):
        tid = os.path.relpath(d, a.root)
        if is_dev(tid):
            continue
        try:
            t = load_task_dir(d, a.root)
        except Exception:
            t = None
        if t and isinstance(t["instruction"], str) and not dec.hit(t["instruction"]) and len(t["gold"]) <= 400:
            tasks.append(t)
    return tasks


def values_one(args):
    """Data-movement trajectory, or None when the task isn't one (formula answers, values not found in the input)."""
    t, root, workdir = args
    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
        if len(t["gold"]) > 200 or any(v is None or isinstance(v, bool) for v in t["gold"].values()):
            return None
        tgt = load_workbook(os.path.join(root, t["target_path"]))
        for key in t["gold"]:
            sh, c = key.rsplit("!", 1)
            v = tgt[sh][c].value
            if isinstance(v, str) and v.startswith("="):
                return None
        inp = load_workbook(os.path.join(root, t["input_path"]), data_only=True)
        answer = set(t["gold"])
        where = {}  # value -> (sheet, col, row) of its first occurrence outside the answer cells
        for ws in inp.worksheets:
            for row in ws.iter_rows(min_row=1, max_row=min(ws.max_row or 1, 400), max_col=min(ws.max_column or 1, 40)):
                for cell in row:
                    if cell.value is None or f"{ws.title}!{cell.coordinate}" in answer:
                        continue
                    where.setdefault(str(cell.value), (ws.title, cell.column, cell.row))
        src = [where.get(str(v)) for v in t["gold"].values()]
        if any(s is None for s in src):
            return None
        box = {}
        for sh, c, r in src:
            b = box.setdefault(sh, [c, r, c, r])
            box[sh] = [min(b[0], c), min(b[1], r), max(b[2], c), max(b[3], r)]
        reads = []
        for sh, (c1, r1, c2, r2) in box.items():
            top0 = 1 if r1 <= 3 else r1 - 1
            if c2 - c1 > 14 or r2 - top0 > 119:
                return None
            for top in range(top0, r2 + 1, 40):
                reads.append((sh, f"{get_column_letter(c1)}{top}:{get_column_letter(c2)}{min(r2, top + 39)}"))
        if len(reads) > 3:
            return None
        rng_ = task_rng(t["id"], "values")
        env = WorkbookEnv(os.path.join(root, t["input_path"]), workdir)
        msgs = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": task_prompt(t, env)}]
        call = Recorder(env, msgs)
        if len(env.wb.sheetnames) > 1 or rng_.random() < 0.4:
            call("list_sheets")
        for sh, r in reads:
            call("read_range", sheet=sh, range=r)
        for sheet, rng in t["targets"]:
            name = resolve_sheet(env.wb, sheet)
            vals = {k.rsplit("!", 1)[1]: v for k, v in t["gold"].items() if k.rsplit("!", 1)[0] == name}
            if set(vals) != set(cells_in(rng)):
                return None
            if rng_.random() < 0.4:
                call("read_range", sheet=name, range=rng)
            grid = [[v if isinstance(v, str) else str(v) for v in row] for row in grid_of(rng, vals)]
            call("write_range", sheet=name, start_cell=cells_in(rng)[0], values=grid)
            call("recalculate", sheet=name, range=rng)
        loc = ", ".join(f"'{s}'!{r}" for s, r in t["targets"])
        msgs.append({"role": "assistant", "content": rng_.choice(SUMMARIES).format(s=f"Wrote the requested values to {loc}")})
        p = env.save_final()
        noop = os.path.join(workdir, "noop.xlsx")
        load_workbook(os.path.join(root, t["input_path"])).save(noop)
        st = recalc([p, noop])
        if not st.get(p) or not all(_check_wb(p, t["gold"])):
            return None
        if st.get(noop) and all(_check_wb(noop, t["gold"])):
            return None
        return {"messages": msgs, "tools": TOOLS, "enable_thinking": False, "source": "agent_values", "task_id": t["id"]}
    except Exception:
        return None


def values(a):
    tasks = _task_pool(a, spreadsheetbench_dec(a.root))
    random.Random(2).shuffle(tasks)
    wd = tempfile.mkdtemp()
    jobs = [(t, a.root, os.path.join(wd, f"v{k}")) for k, t in enumerate(tasks)]
    with ThreadPoolExecutor(12) as ex:
        rows = [r for r in ex.map(values_one, jobs) if r][: a.n]
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"values: kept {len(rows)} verified data-movement trajectories from {len(tasks)} tasks -> {a.out}")


def selfplay(a):
    from evalkit.engine import make_engine
    from openpyxl import load_workbook
    tasks = _task_pool(a, spreadsheetbench_dec(a.root))
    random.Random(1).shuffle(tasks)
    tasks = tasks[: a.n]
    print("selfplay tasks:", len(tasks), "model:", a.model, flush=True)
    engine = make_engine(a.model)
    rows, wd, n_ok, n_eps = [], tempfile.mkdtemp(), 0, 0
    for s in range(0, len(tasks), 700):
        chunk = tasks[s:s + 700]
        for att in range(a.attempts):
            eps = run_episodes(engine, chunk, a.root, os.path.join(wd, f"c{s}_{att}"), max_turns=10,
                               max_tokens=4096 if a.thinking else 1024, temperature=a.temperature, top_p=0.95, top_k=64,
                               seed=100 * att + s + 7 * a.seed, thinking=a.thinking)
            n_eps += len(eps)
            eps = [e for e in score_episodes(eps) if e["score"]["ok"] and e["env"].n_writes > 0 and e["end"] == "answered"]
            n_ok += len(eps)
            # no-op control for winners: the untouched input must not already pass
            noop = []
            for k, e in enumerate(eps):
                p = os.path.join(wd, f"noop_{s}_{att}_{k}.xlsx")
                load_workbook(os.path.join(a.root, e["task"]["input_path"])).save(p)
                noop.append(p)
            st = recalc(noop)
            for e, p in zip(eps, noop):
                if st.get(p) and all(_check_wb(p, e["task"]["gold"])):
                    continue
                seq = [m["tool_calls"][0]["function"]["name"] for m in e["messages"] if m.get("tool_calls")]
                rows.append({"messages": e["messages"], "tools": TOOLS, "enable_thinking": a.thinking,
                             "source": f"agent_selfplay_{a.tag}", "task_id": e["task"]["id"], "n_calls": e["n_calls"],
                             "seq": "-".join(seq)})
            print(f"  chunk {s} attempt {att}: {len(rows)} successful trajectories so far ({n_ok}/{n_eps} episodes passed)", flush=True)
    by_task = {}
    for r in sorted(rows, key=lambda r: r["n_calls"]):  # shortest first, distinct tool sequences per task
        kept = by_task.setdefault(r["task_id"], [])
        if len(kept) < a.per_task and all(k["seq"] != r["seq"] for k in kept):
            kept.append(r)
    uniq = [r for rs in by_task.values() for r in rs]
    with open(a.out, "w") as f:
        for r in uniq:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"selfplay: {len(by_task)} tasks solved, {len(uniq)} trajectories kept -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oracle", "values", "selfplay"], required=True)
    ap.add_argument("--root", default="/content/srl")
    ap.add_argument("--records", default="/content/v2/data/srl_records.jsonl")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thinking", action="store_true", help="selfplay: thinking on; thoughts are kept in the rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"oracle": oracle, "values": values, "selfplay": selfplay}[a.mode](a)


if __name__ == "__main__":
    main()
