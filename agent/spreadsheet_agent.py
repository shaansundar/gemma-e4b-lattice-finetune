"""
Agentic spreadsheet harness (Gemma-4 native tool calling). Shared by the benchmark, training-data generation
(oracle and self-play trajectories) and the offline app's tool schema.

Episode: system + user(task, workbook overview, answer location) -> model calls tools -> environment executes on an
openpyxl working copy -> ... -> model answers without a tool call (or hits max_turns). Scoring saves the working
copy, recalculates it with LibreOffice and requires every answer cell to equal target.xlsx (SpreadsheetBench
"all cells match" Pass@1).
"""
import json, os, shutil, sys, tempfile, uuid
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.sheets import (recalc, values_equal, xlfn, unxlfn, cells_in, parse_positions, resolve_sheet,
                            render_grid, fmt_val)
from evalkit.chat import render, parse_tool_calls, split_thinking, assistant_tool_message, tool_message

SYSTEM_AGENT = (
    "You are a spreadsheet agent working on an Excel workbook through tools. Inspect the cells you need with "
    "read_range, then write formulas or values with write_cell / write_range, copy a formula across a range with "
    "fill_formula, and check computed results with recalculate. Prefer formulas over hardcoded results when the task "
    "asks for computed values, and only change the cells the task asks for. When the answer cells are complete, "
    "reply with a one-line summary and no tool call.")

_STR = {"type": "string"}
TOOLS = [
    {"type": "function", "function": {"name": "list_sheets", "description": "List worksheet names and their used ranges.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_range",
                                      "description": "Read cells in an A1 range of a worksheet (max 40 rows x 15 columns). Formula cells show their formula.",
                                      "parameters": {"type": "object", "properties": {
                                          "sheet": {"type": "string", "description": "Worksheet name"},
                                          "range": {"type": "string", "description": "A1-style range, e.g. A1:F20"}},
                                          "required": ["sheet", "range"]}}},
    {"type": "function", "function": {"name": "write_cell",
                                      "description": "Write one cell: a formula starting with = (e.g. =SUM(B2:B9)) or a literal value.",
                                      "parameters": {"type": "object", "properties": {
                                          "sheet": {"type": "string", "description": "Worksheet name"},
                                          "cell": {"type": "string", "description": "Cell address, e.g. D2"},
                                          "value": {"type": "string", "description": "Formula or literal value"}},
                                          "required": ["sheet", "cell", "value"]}}},
    {"type": "function", "function": {"name": "write_range",
                                      "description": "Write a 2-D block of formulas/values starting at a cell (rows of columns).",
                                      "parameters": {"type": "object", "properties": {
                                          "sheet": {"type": "string", "description": "Worksheet name"},
                                          "start_cell": {"type": "string", "description": "Top-left cell, e.g. A2"},
                                          "values": {"type": "array", "description": "List of rows; each row is a list of values or formulas",
                                                     "items": {"type": "array", "items": {"type": "string"}}}},
                                          "required": ["sheet", "start_cell", "values"]}}},
    {"type": "function", "function": {"name": "fill_formula",
                                      "description": "Copy the formula in source_cell to every cell of target_range, adjusting relative references like Excel fill.",
                                      "parameters": {"type": "object", "properties": {
                                          "sheet": {"type": "string", "description": "Worksheet name"},
                                          "source_cell": {"type": "string", "description": "Cell holding the formula, e.g. D2"},
                                          "target_range": {"type": "string", "description": "Range to fill, e.g. D2:D40"}},
                                          "required": ["sheet", "source_cell", "target_range"]}}},
    {"type": "function", "function": {"name": "recalculate",
                                      "description": "Recalculate the workbook and return computed values for a range (errors such as #N/A are shown).",
                                      "parameters": {"type": "object", "properties": {
                                          "sheet": {"type": "string", "description": "Worksheet name"},
                                          "range": {"type": "string", "description": "A1-style range to show"}},
                                          "required": ["sheet", "range"]}}},
]
MAX_ROWS, MAX_COLS, MAX_OBS_CHARS = 40, 15, 6000


def _coerce(v):
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    s = str(v)
    if s.startswith("="):
        return xlfn(s)
    try:
        return int(s) if s.strip().lstrip("-").isdigit() else float(s)
    except ValueError:
        return s


class WorkbookEnv:
    def __init__(self, input_path, workdir):
        from openpyxl import load_workbook
        os.makedirs(workdir, exist_ok=True)
        self.workdir = workdir
        self.path = os.path.join(workdir, "work.xlsx")
        shutil.copy(input_path, self.path)
        self.wb = load_workbook(self.path)
        for ws in self.wb.worksheets:
            ws._images = []  # images don't affect cell values, and openpyxl can't re-save a loaded image twice
        self.cached = load_workbook(input_path, data_only=True)  # Excel-cached values for display
        self.n_writes = 0

    def overview(self):
        parts = [f"'{ws.title}' ({ws.dimensions})" for ws in self.wb.worksheets]
        return f"{len(parts)} sheet(s): " + ", ".join(parts)

    def _ws(self, sheet):
        name = resolve_sheet(self.wb, sheet)
        if name is None:
            raise ValueError(f"no sheet named {sheet!r}; sheets are {self.wb.sheetnames}")
        return self.wb[name]

    def _bounds(self, rng):
        from openpyxl.utils import range_boundaries
        c1, r1, c2, r2 = range_boundaries(rng.replace("$", ""))
        c1, r1 = c1 or 1, r1 or 1
        c2, r2 = c2 or c1, r2 or r1
        return c1, r1, min(c2, c1 + MAX_COLS - 1), min(r2, r1 + MAX_ROWS - 1), (c2 - c1 + 1 > MAX_COLS or r2 - r1 + 1 > MAX_ROWS)

    def list_sheets(self):
        return self.overview()

    def read_range(self, sheet, range):
        ws = self._ws(sheet)
        c1, r1, c2, r2, clipped = self._bounds(range)
        cw = self.cached[ws.title] if ws.title in self.cached.sheetnames else ws
        grid = render_grid(cw, range_rows(r1, r2), list(range_cols(c1, c2)), ws_formulas=ws)
        # cells written during this episode show their new literal values
        note = " (clipped to 40x15)" if clipped else ""
        return (f"Sheet '{ws.title}'{note}:\n" + grid)[:MAX_OBS_CHARS]

    def write_cell(self, sheet, cell, value):
        ws = self._ws(sheet)
        ws[cell.replace("$", "")] = _coerce(value)
        self.cached[ws.title][cell.replace("$", "")] = None if str(value).startswith("=") else _coerce(value)
        self.n_writes += 1
        return f"OK: {ws.title}!{cell} = {unxlfn(str(value))[:200]}"

    def write_range(self, sheet, start_cell, values):
        from openpyxl.utils.cell import coordinate_from_string, column_index_from_string, get_column_letter
        ws = self._ws(sheet)
        col, row = coordinate_from_string(start_cell.replace("$", ""))
        c0 = column_index_from_string(col)
        n = 0
        rows = values if isinstance(values, list) else [[values]]
        for i, r in enumerate(rows[:500]):
            r = r if isinstance(r, list) else [r]
            for j, v in enumerate(r[:100]):
                addr = f"{get_column_letter(c0 + j)}{row + i}"
                ws[addr] = _coerce(v)
                self.cached[ws.title][addr] = None if str(v).startswith("=") else _coerce(v)
                n += 1
        self.n_writes += n
        return f"OK: wrote {n} cell(s) starting at {ws.title}!{start_cell}"

    def fill_formula(self, sheet, source_cell, target_range):
        from openpyxl.formula.translate import Translator
        ws = self._ws(sheet)
        src = source_cell.replace("$", "")
        f = ws[src].value
        if not (isinstance(f, str) and f.startswith("=")):
            return f"ERROR: {src} does not contain a formula"
        cells = cells_in(target_range.replace("$", ""))
        if len(cells) > 5000:
            return "ERROR: target range too large (max 5000 cells)"
        base = unxlfn(f)
        for c in cells:
            if c != src:
                ws[c] = xlfn(Translator(base, origin=src).translate_formula(c))
                self.cached[ws.title][c] = None
        self.n_writes += len(cells)
        return f"OK: filled {len(cells)} cell(s) in {ws.title}!{target_range} from {src}"

    def recalculate(self, sheet, range):
        from openpyxl import load_workbook
        ws = self._ws(sheet)
        tmp = os.path.join(self.workdir, f"recalc_{uuid.uuid4().hex[:8]}.xlsx")
        self.wb.save(tmp)
        st = recalc([tmp])
        if not st.get(tmp):
            return "ERROR: recalculation failed"
        vals = load_workbook(tmp, data_only=True)[ws.title]
        c1, r1, c2, r2, clipped = self._bounds(range)
        out = render_grid(vals, range_rows(r1, r2), list(range_cols(c1, c2)))
        os.remove(tmp)
        return (f"Computed values in '{ws.title}'{' (clipped)' if clipped else ''}:\n" + out)[:MAX_OBS_CHARS]

    def execute(self, call):
        name, args = call["name"], call.get("arguments") or {}
        fn = {"list_sheets": self.list_sheets, "read_range": self.read_range, "write_cell": self.write_cell,
              "write_range": self.write_range, "fill_formula": self.fill_formula, "recalculate": self.recalculate}.get(name)
        if fn is None:
            return f"ERROR: unknown tool {name!r}"
        try:
            return fn(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:  # environment errors are shown to the model, not raised
            return f"ERROR: {type(e).__name__}: {str(e)[:300]}"

    def save_final(self):
        out = os.path.join(self.workdir, "final.xlsx")
        self.wb.save(out)
        return out


def range_rows(r1, r2):
    return list(range(r1, r2 + 1))


def range_cols(c1, c2):
    return range(c1, c2 + 1)


# ---------------- tasks ----------------

def task_prompt(task, env):
    loc = ", ".join(f"'{s}'!{r}" for s, r in task["targets"])
    return (f"{task['instruction'].strip()[:4000]}\n\nWorkbook: {env.overview()}\n"
            f"Answer location: {loc}\n"
            "Use the tools to inspect and edit the workbook so the answer cells hold the correct result.")


def load_task_dir(task_dir, root):
    """instruction.json + target.xlsx -> task dict with gold values (None if the task can't be parsed)."""
    from openpyxl import load_workbook
    ins = json.load(open(os.path.join(task_dir, "instruction.json")))
    tgt = load_workbook(os.path.join(task_dir, "target.xlsx"), data_only=True)
    inp = load_workbook(os.path.join(task_dir, "input.xlsx"), read_only=True)
    targets, gold = [], {}
    for sh, rng in parse_positions(ins["answer_position"], tgt.active.title):
        name = resolve_sheet(tgt, sh)
        if not name or name not in inp.sheetnames:
            return None
        cells = cells_in(rng)
        if len(cells) > 2000:
            return None
        targets.append((name, rng))
        for c in cells:
            v = tgt[name][c].value
            gold[f"{name}!{c}"] = v if v is None or isinstance(v, (bool, int, float, str)) else str(v)
    return {"id": os.path.relpath(task_dir, root), "instruction": ins["instruction"], "targets": targets, "gold": gold,
            "input_path": os.path.relpath(os.path.join(task_dir, "input.xlsx"), root),
            "target_path": os.path.relpath(os.path.join(task_dir, "target.xlsx"), root)}


def _check_wb(path, gold):
    from openpyxl import load_workbook
    try:
        wb = load_workbook(path, data_only=True)
    except Exception:  # a recalculated file openpyxl can't parse counts as a failed check, never a crash
        return [False] * len(gold)
    hits = []
    for key, g in gold.items():
        sh, c = key.rsplit("!", 1)
        hits.append(values_equal(wb[sh][c].value if sh in wb.sheetnames else None, g))
    return hits


def prepare_tasks(task_dirs, root, workdir):
    """Gradability filter: target.xlsx round-tripped through openpyxl+LibreOffice must reproduce its own answer
    values, and the untouched input must NOT already pass (no-op control). Returns (kept, stats)."""
    from openpyxl import load_workbook
    os.makedirs(workdir, exist_ok=True)
    tasks, rt_paths, noop_paths = [], [], []
    for k, d in enumerate(task_dirs):
        try:
            t = load_task_dir(d, root)
        except Exception:
            t = None
        if t is None:
            continue
        try:
            p_rt, p_noop = os.path.join(workdir, f"rt_{k}.xlsx"), os.path.join(workdir, f"noop_{k}.xlsx")
            load_workbook(os.path.join(root, t["target_path"])).save(p_rt)
            load_workbook(os.path.join(root, t["input_path"])).save(p_noop)
        except Exception:
            continue
        tasks.append(t)
        rt_paths.append(p_rt)
        noop_paths.append(p_noop)
    st = recalc(rt_paths + noop_paths)
    kept, stats = [], {"parsed": len(tasks), "recalc_failed": 0, "not_reproducible": 0, "noop_passes": 0}
    for t, prt, pno in zip(tasks, rt_paths, noop_paths):
        if not (st.get(prt) and st.get(pno)):
            stats["recalc_failed"] += 1
            continue
        if not all(_check_wb(prt, t["gold"])):
            stats["not_reproducible"] += 1
            continue
        if all(_check_wb(pno, t["gold"])):
            stats["noop_passes"] += 1
            continue
        kept.append(t)
    stats["kept"] = len(kept)
    return kept, stats


# ---------------- episodes ----------------

def run_episodes(engine, tasks, root, workdir, max_turns=10, max_tokens=1024, temperature=0.0, top_p=1.0, top_k=-1,
                 seed=0, thinking=False, log_every=1):
    tok = engine.tok
    eps = []
    for k, t in enumerate(tasks):
        env = WorkbookEnv(os.path.join(root, t["input_path"]), os.path.join(workdir, f"ep{k}"))
        msgs = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": task_prompt(t, env)}]
        eps.append({"task": t, "env": env, "messages": msgs, "done": False, "turns": 0, "n_calls": 0, "end": None})
    for turn in range(max_turns):
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        texts = [render(tok, e["messages"], TOOLS, thinking, add_generation_prompt=True) for e in active]
        outs = engine.generate(texts, max_tokens, temperature=temperature, top_p=top_p, top_k=top_k, n=1,
                               stop=["<|tool_response>", "<turn|>"], seed=seed + 1000 * turn)

        def step(pair):
            e, out = pair
            text, finish = out[0]["text"], out[0]["finish"]
            e["turns"] += 1
            if finish == "prompt_too_long":
                e["done"], e["end"] = True, "context_full"
                return
            thought = ""
            if thinking:  # only calls after the thought channel count; a cut-off thought makes none
                thought, after, closed = split_thinking(text)
                calls = parse_tool_calls(after) if closed else []
            else:
                calls = parse_tool_calls(text)
            if not calls:
                _, final, _ = split_thinking(text)
                msg = {"role": "assistant", "content": final or "Done."}
                if thought:  # kept in history: the chat template renders earlier thoughts, and training rows include them
                    msg["reasoning_content"] = thought
                e["messages"].append(msg)
                e["done"], e["end"] = True, "answered" if finish != "length" else "length"
                return
            calls = calls[:6]
            k0 = e["n_calls"]
            e["n_calls"] += len(calls)
            msg = assistant_tool_message(calls, k0)
            if thought:
                msg["reasoning_content"] = thought
            e["messages"].append(msg)
            for j, c in enumerate(calls):
                e["messages"].append(tool_message(f"call_{k0 + j}", c["name"], e["env"].execute(c)))

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(step, zip(active, outs)))
        if log_every and turn % log_every == 0:
            print(f"  turn {turn}: {sum(not e['done'] for e in eps)}/{len(eps)} still active", flush=True)
    for e in eps:
        if not e["done"]:
            e["done"], e["end"] = True, "max_turns"
    return eps


def score_episodes(eps):
    paths = []
    for e in eps:
        try:
            paths.append(e["env"].save_final())
        except Exception:  # an unsavable workbook is a harness error for that episode, never a crash
            paths.append(None)
    st = recalc([p for p in paths if p])
    for e, p in zip(eps, paths):
        if p is None:
            e["score"] = {"ok": False, "cell_acc": 0.0, "harness_error": "save_failed"}
            continue
        if not st.get(p):
            e["score"] = {"ok": False, "cell_acc": 0.0, "harness_error": "recalc_failed"}
            continue
        hits = _check_wb(p, e["task"]["gold"])
        e["score"] = {"ok": bool(hits) and all(hits), "cell_acc": sum(hits) / max(1, len(hits)), "harness_error": None}
    return eps


def episode_record(e):
    return {"id": e["task"]["id"], **e["score"], "turns": e["turns"], "n_calls": e["n_calls"], "end": e["end"],
            "n_writes": e["env"].n_writes, "messages": e["messages"][1:]}
