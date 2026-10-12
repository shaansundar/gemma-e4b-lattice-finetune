"""
HarnessBackend — what the in-app model talks to: MCP tool calls in, compact text observations out.

This module is the reference implementation of the assistant harness. The Rust side in Lattice must produce the same
observation text for the same tool results (golden fixtures in tests/golden/ keep the two in step):

- read_range   -> markdown grid like v2's training harness, cells as displayed (dates, %, currency); formula cells
                  show `=FORMULA→displayed value`; clipped to 40x15
- get_cell     -> one line: value, type, formula, display text, non-default style
- inspect_workbook -> short workbook summary (sheets, used ranges, tables, charts, names, selection)
- list_commands / list_functions -> one line per hit, at most 12
- lattice_docs -> top documentation sections (assistant-only tool, answered from the bundled docs index)
- anything else -> `OK {minified json}`; failures -> `ERROR: message`

Guardrails: risky commands (file/app/window, sheet deletion, open/save/new workbook) go through `confirm(call)`,
which the app implements as a one-click confirmation; a decline is reported to the model as `DECLINED: ...`.
"""
import json, re

from .mcp_client import LatticeMCP

MAX_ROWS, MAX_COLS, MAX_LIST = 40, 15, 12
RISKY_TOOLS = {"open_workbook", "save_workbook", "new_workbook"}
RISKY_COMMAND = re.compile(r"^(file|app|window)\.|^(home\.deleteSheet|sheet\.delete)$")
DEFAULT_FONT = ("Calibri", 11.0)


def is_risky(name, args):
    if name in RISKY_TOOLS:
        return True
    return name == "execute_command" and bool(RISKY_COMMAND.search(str((args or {}).get("command", ""))))


def col_letter(n):
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def col_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def split_ref(ref):
    """'B4' -> (2, 4); returns None for anything else."""
    m = re.fullmatch(r"\$?([A-Z]{1,3})\$?(\d+)", ref or "")
    return (col_index(m.group(1)), int(m.group(2))) if m else None


def fmt_scalar(v, max_chars=40):
    if v is None:
        return ""
    if isinstance(v, dict) and "error" in v:  # engine error values, e.g. {"error": "#DIV/0!"}
        return str(v["error"])
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        v = round(v, 6)
    s = str(v).replace("\n", " ").replace("|", "/")
    return s if len(s) <= max_chars else s[: max_chars - 1] + "…"


def render_grid(sheet, top_left, formulas, values, note=""):
    """formulas/values: equally shaped 2-D lists from read_range (formulas=true / default)."""
    c0, r0 = split_ref(top_left) or (1, 1)
    ncols = min(MAX_COLS, max((len(r) for r in formulas), default=0))
    rows = formulas[:MAX_ROWS]
    clipped = len(formulas) > MAX_ROWS or max((len(r) for r in formulas), default=0) > MAX_COLS
    head = f"'{sheet}'!{top_left}:{col_letter(c0 + max(ncols, 1) - 1)}{r0 + max(len(rows), 1) - 1}"
    lines = [head + (" (clipped to 40 rows x 15 columns)" if clipped else "") + note,
             "| row | " + " | ".join(col_letter(c0 + j) for j in range(ncols)) + " |"]
    for i, frow in enumerate(rows):
        vrow = values[i] if i < len(values) else []
        cells = []
        for j in range(ncols):
            f = frow[j] if j < len(frow) else None
            v = vrow[j] if j < len(vrow) else None
            if isinstance(f, str) and f.startswith("="):
                cells.append(fmt_scalar(f, 60) + "→" + fmt_scalar(v, 24))
            else:
                cells.append(fmt_scalar(v if v is not None else f))
        lines.append(f"| {r0 + i} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _color(c):
    if isinstance(c, dict) and "Rgb" in c:
        return f"#{int(c['Rgb']):06X}"
    if isinstance(c, dict) and "Theme" in c:
        return f"theme{c['Theme']}"
    return None


def style_summary(st):
    out = []
    font = (st or {}).get("font") or {}
    bits = [k for k in ("bold", "italic", "strike") if font.get(k)]
    if font.get("underline") not in (None, "None"):
        bits.append("underline")
    if (font.get("name"), font.get("size")) != DEFAULT_FONT and font.get("name"):
        bits.append(f"{font.get('name')} {fmt_scalar(font.get('size'))}")
    if _color(font.get("color")):
        bits.append(f"color {_color(font.get('color'))}")
    if bits:
        out.append("font " + " ".join(bits))
    fill = (st or {}).get("fill") or {}
    if fill.get("pattern") not in (None, "None") and _color(fill.get("fg")):
        out.append(f"fill {_color(fill.get('fg'))}")
    nf = (st or {}).get("num_fmt") or (st or {}).get("numFmt")
    if nf and nf != "General":
        out.append(f"format {json.dumps(nf)}")
    al = (st or {}).get("align") or {}
    if al.get("h") not in (None, "General"):
        out.append(f"align {str(al['h']).lower()}")
    if al.get("wrap"):
        out.append("wrap")
    edges = [e for e, b in ((st or {}).get("borders") or {}).items() if isinstance(b, dict) and b.get("style") not in (None, "None")]
    if edges:
        out.append("borders " + ",".join(sorted(edges)))
    return "; ".join(out)


def render_cell(r):
    parts = []
    if r.get("formula"):
        parts.append(f"formula {r['formula']}")
    parts.append(f"value {fmt_scalar(r.get('value'), 80) or '(empty)'}")
    if r.get("display") not in (None, "", fmt_scalar(r.get("value"))):
        parts.append(f"shows {json.dumps(r['display'])}")
    for k in ("spill", "spilledFrom", "merge", "comment", "hyperlink"):
        if r.get(k):
            parts.append(f"{k} {fmt_scalar(r[k] if not isinstance(r[k], dict) else json.dumps(r[k]), 80)}")
    st = style_summary(r.get("style"))
    if st:
        parts.append("style " + st)
    return f"{r.get('cell')}: " + " | ".join(parts)


def render_workbook(w, undo=True):
    sheets = w.get("sheets") or []
    active = sheets[w.get("activeSheet", 0)]["name"] if sheets and w.get("activeSheet", 0) < len(sheets) else "?"
    title = w.get("title") or w.get("path") or "untitled"
    lines = [f"Workbook {json.dumps(title)}{' (unsaved changes)' if w.get('dirty') else ''} · active sheet '{active}' · "
             f"selection {w.get('selection')} (active cell {w.get('activeCell')})"
             + (f" · calc {w.get('calcMode')}" if w.get("calcMode") not in (None, "Automatic") else "")]
    for s in sheets:
        bits = [f"- '{s.get('name')}' used {s.get('usedRange') or '(empty)'}"]
        if s.get("visibility") not in (None, "Visible"):
            bits.append(str(s["visibility"]).lower())
        for t in s.get("tables") or []:
            cols = ", ".join(t.get("columns") or [])
            bits.append(f"table {t.get('name')} {t.get('range')} [{cols}]")
        charts = [f"#{c.get('id')} {str(c.get('kind', '')).lower()} {json.dumps(c.get('title') or '')} at {c.get('at')}" for c in s.get("charts") or []]
        if charts:
            bits.append("charts: " + ", ".join(charts))
        if s.get("autofilter"):
            bits.append(f"autofilter {s['autofilter']}")
        fr = s.get("freeze")
        if isinstance(fr, list) and len(fr) == 2 and any(fr):
            bits.append(f"frozen {fr[0]} rows, {fr[1]} columns")
        for k, label in (("conditionalFormats", "conditional formats"), ("validations", "validations"), ("comments", "comments"),
                         ("images", "images"), ("shapes", "shapes")):
            if s.get(k):
                bits.append(f"{label} {s[k]}")
        if s.get("merges"):
            bits.append(f"merged {', '.join(s['merges'][:6])}")
        if s.get("protected"):
            bits.append("protected")
        lines.append(" · ".join(bits))
    names = w.get("names") or []
    if names:
        lines.append("Names: " + ", ".join(f"{n.get('name')}={n.get('refersTo', n.get('formula', ''))}" if isinstance(n, dict) else str(n) for n in names[:12]))
    if undo and w.get("undo"):
        lines.append("Undo history (latest last): " + ", ".join(str(u) for u in (w["undo"] or [])[-4:]))
    return "\n".join(lines)


def render_commands(rows):
    out = []
    for c in rows[:MAX_LIST]:
        menu = " > ".join(c.get("menu") or [])
        out.append(f"{c.get('id')} — {c.get('label')}" + (f" [{menu}]" if menu else "") + f" params {fmt_scalar(c.get('params'), 220)}")
    more = len(rows) - MAX_LIST
    return "\n".join(out) + (f"\n(+{more} more; narrow the search)" if more > 0 else "") if out else "No matching commands."


def render_functions(rows):
    out = [f"{f.get('signature')} — {fmt_scalar(f.get('description'), 160)}" for f in rows[:MAX_LIST]]
    more = len(rows) - MAX_LIST
    return "\n".join(out) + (f"\n(+{more} more; narrow the search)" if more > 0 else "") if out else "No matching functions."


def minified(v, limit=400):
    s = json.dumps(v, separators=(",", ":"), sort_keys=True, default=str)
    return s if len(s) <= limit else s[: limit - 1] + "…"


class HarnessBackend:
    def __init__(self, mcp: LatticeMCP, docs=None, confirm=None, max_cells_per_write=5000):
        self.mcp, self.docs = mcp, docs
        self.confirm = confirm or (lambda call: True)
        self.max_cells = max_cells_per_write
        self.n_writes = 0

    def run(self, name, args):
        """One model tool call -> observation text."""
        args = args if isinstance(args, dict) else {}
        if name == "lattice_docs":
            if self.docs is None:
                return "ERROR: documentation index is not available"
            return self.docs.render(str(args.get("search", "")))
        if is_risky(name, args) and not self.confirm({"name": name, "arguments": args}):
            what = args.get("command") if name == "execute_command" else name
            return f"DECLINED: the user did not confirm {what}. Tell them what you would do instead of retrying."
        if name == "write_range":
            vals = args.get("values")
            n = sum(len(r) if isinstance(r, list) else 1 for r in vals) if isinstance(vals, list) else 0
            if n > self.max_cells:
                return f"ERROR: write_range is limited to {self.max_cells} cells per call; use fill commands for large ranges"
        if name == "read_range":
            return self._read(args)
        ok, res = self.mcp.call(name, args)
        if not ok:
            return "ERROR: " + fmt_scalar(re.sub(r"^(tools/call: )?[a-z_]+: ", "", str(res)), 300)
        if name not in ("get_cell", "inspect_workbook", "list_commands", "list_functions", "evaluate_formula"):
            self.n_writes += 1
        if name == "get_cell":
            return render_cell(res)
        if name == "inspect_workbook":
            return render_workbook(res)
        if name == "list_commands":
            return render_commands(res if isinstance(res, list) else res.get("commands", []))
        if name == "list_functions":
            return render_functions(res if isinstance(res, list) else res.get("functions", []))
        if name == "evaluate_formula":
            return f"{res.get('formula')} = {fmt_scalar(res.get('result'), 200)}"
        return "OK" if res is None else "OK " + minified(res)

    def _read(self, args):
        a = {k: v for k, v in args.items() if k in ("range", "sheet")}
        ok_f, rf = self.mcp.call("read_range", {**a, "formulas": True})
        if not ok_f:
            return "ERROR: " + fmt_scalar(re.sub(r"^(tools/call: )?[a-z_]+: ", "", str(rf)), 300)
        ok_v, rv = self.mcp.call("read_range", {**a, "formatted": True})  # display text: dates, %, currency as shown
        values = rv.get("values", []) if ok_v else []
        rng = str(rf.get("range", ""))
        top_left = rng.split(":")[0].split("!")[-1] or "A1"
        return render_grid(rf.get("sheet", ""), top_left, rf.get("values", []), values)
