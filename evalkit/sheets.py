"""
Spreadsheet helpers shared by the benchmark, the agent harness and the data builders.

- recalc(): headless LibreOffice recalculation, parallel workers with persistent profiles that force
  "always recalculate on load", per-file retry, and an explicit ok/failed status per file.
- values_equal(): strict cell comparison (numbers vs numbers, text vs text, dates by serial).
- parse_answer(): pull `CELL: =FORMULA` pairs (or a bare formula) out of free-form model text.
- snapshot(): compact grid rendering of a worksheet region for prompts.
"""
import datetime, os, queue, re, shutil, subprocess, tempfile, threading
from concurrent.futures import ThreadPoolExecutor

SOFFICE = os.environ.get("SOFFICE", "soffice")
PROFILE_ROOT = os.environ.get("LO_PROFILE_ROOT", "/tmp/lo_profiles")
N_WORKERS = int(os.environ.get("LO_WORKERS", "8"))

# Force "always recalculate" for OOXML/ODF on load, so cached values never mask a formula result
_RECALC_XCU = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Calc/Formula/Load"><prop oor:name="OOXMLRecalcMode" oor:op="fuse"><value>0</value></prop></item>
<item oor:path="/org.openoffice.Office.Calc/Formula/Load"><prop oor:name="ODFRecalcMode" oor:op="fuse"><value>0</value></prop></item>
</oor:items>
"""

_profiles = queue.Queue()
_profiles_lock = threading.Lock()
_profiles_ready = False


def _init_profiles():
    global _profiles_ready
    with _profiles_lock:
        if _profiles_ready:
            return
        for k in range(N_WORKERS):
            prof = os.path.join(PROFILE_ROOT, f"w{k}")
            os.makedirs(os.path.join(prof, "user"), exist_ok=True)
            xcu = os.path.join(prof, "user", "registrymodifications.xcu")
            if not os.path.exists(xcu):
                open(xcu, "w").write(_RECALC_XCU)
            _profiles.put(prof)
        _profiles_ready = True


def _convert(paths, outdir, timeout=300):
    """One soffice process converting `paths` into `outdir`, using a free worker profile."""
    _init_profiles()
    prof = _profiles.get()
    try:
        cmd = [SOFFICE, f"-env:UserInstallation=file://{prof}", "--headless", "--norestore", "--calc",
               "--convert-to", "xlsx", "--outdir", outdir, *paths]
        try:
            subprocess.run(cmd, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-f", prof], capture_output=True)  # kill the hung instance on this profile
    finally:
        _profiles.put(prof)


def _recalc_batch(batch):
    """Recalculate a list of xlsx paths in place; returns {path: ok}."""
    with tempfile.TemporaryDirectory() as root:
        stage, out = os.path.join(root, "in"), os.path.join(root, "out")
        os.makedirs(stage)
        os.makedirs(out)
        staged = []
        for j, p in enumerate(batch):
            s = os.path.join(stage, f"f{j}.xlsx")  # unique names: outputs are written by basename
            shutil.copy(p, s)
            staged.append(s)
        _convert(staged, out)
        res = {}
        for j, p in enumerate(batch):
            q = os.path.join(out, f"f{j}.xlsx")
            ok = os.path.exists(q) and os.path.getsize(q) > 0
            if ok:
                shutil.move(q, p)
            res[p] = ok
        return res


def recalc(paths, chunk=16):
    """Recalculate xlsx files in place with LibreOffice. Returns {path: ok}; failures are retried one by one."""
    paths = list(dict.fromkeys(paths))
    if not paths:
        return {}
    batches = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
    status = {}
    with ThreadPoolExecutor(N_WORKERS) as ex:
        for r in ex.map(_recalc_batch, batches):
            status.update(r)
    failed = [p for p, ok in status.items() if not ok]
    if failed:
        with ThreadPoolExecutor(N_WORKERS) as ex:
            for r in ex.map(lambda p: _recalc_batch([p]), failed):
                status.update(r)
    return status


# ---------------- formulas ----------------

# Functions newer than Excel 2007 are stored as _xlfn.NAME in the file; openpyxl doesn't add the prefix
XLFN = ["MAXIFS", "MINIFS", "IFS", "SWITCH", "TEXTJOIN", "CONCAT", "XLOOKUP", "XMATCH", "FILTER", "SORT", "SORTBY",
        "UNIQUE", "SEQUENCE", "LET", "LAMBDA", "IFNA", "DAYS", "ISOWEEKNUM", "STDEV.S", "STDEV.P", "VAR.S", "VAR.P",
        "PERCENTILE.INC", "PERCENTILE.EXC", "QUARTILE.INC", "RANK.EQ", "RANK.AVG", "AGGREGATE", "FORECAST.LINEAR",
        "NUMBERVALUE", "CEILING.MATH", "FLOOR.MATH", "XOR", "IMAGE", "TAKE", "DROP", "CHOOSECOLS", "CHOOSEROWS",
        "VSTACK", "HSTACK", "TOCOL", "TOROW", "TEXTBEFORE", "TEXTAFTER", "TEXTSPLIT", "RANDARRAY", "MODE.SNGL",
        "NORM.DIST", "NORM.INV", "T.TEST"]
XLFN_RE = re.compile(r"(?<![\w.])(" + "|".join(re.escape(f) for f in XLFN) + r")\(", re.I)


_XLWS = {"FILTER", "SORT"}  # stored as _xlfn._xlws.NAME in OOXML


def xlfn(formula):
    if not isinstance(formula, str) or not formula.startswith("="):
        return formula
    return XLFN_RE.sub(lambda m: ("_xlfn._xlws." if m.group(1).upper() in _XLWS else "_xlfn.") + m.group(1).upper() + "(", formula)


def unxlfn(formula):
    return formula.replace("_xlfn._xlws.", "").replace("_xlfn.", "") if isinstance(formula, str) else formula


CELL_FORMULA = re.compile(r"\b([A-Z]{1,3}[1-9]\d*)\**`?\s*[:=]\s*\**`?\s*(?==)")
BARE_FORMULA = re.compile(r"(?:^|(?<=[\s`:(*]))=(?=[A-Z_$'(])", re.M)
OPS = set("+-*/&^=<>,")


def clean_formula(f):
    f = f.strip().rstrip("`").strip()
    while f and f[-1] in ".;," and f.count("(") == f.count(")"):
        f = f[:-1].rstrip()
    return f


def locale_commas(f):
    """European-locale ';' argument separators -> ',' (outside string literals)."""
    out, in_str = [], False
    for ch in f:
        if ch == '"':
            in_str = not in_str
        out.append("," if ch == ";" and not in_str else ch)
    return "".join(out)


def grab_formula(s, i):
    """Formula starting at s[i] == '=': runs until whitespace/backtick at paren depth 0 (outside strings)."""
    depth, in_str, j = 0, False, i + 1
    while j < len(s):
        ch = s[j]
        if ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "\n" or ch == "`" or (depth <= 0 and s.startswith("**", j)):
                break
            elif ch == " " and depth <= 0:
                # keep spaces around operators ("=A1 + B1"); otherwise the sentence has resumed
                prev = s[i:j].rstrip()[-1:]
                nxt = s[j:].lstrip()[:1]
                if not (prev in OPS or nxt in OPS):
                    break
        j += 1
    return clean_formula(locale_commas(s[i:j]))


def parse_answer(text, default_cell):
    """Model answer -> {cell: formula}. Accepts `F2: =...` pairs or a bare formula for the default cell."""
    text = text.replace("```excel", "").replace("```", "")
    pairs = {}
    for m in CELL_FORMULA.finditer(text):
        f = grab_formula(text, m.end())
        if len(f) > 1:
            pairs.setdefault(m.group(1), f)
    if not pairs:
        m = BARE_FORMULA.search(text)
        if m:
            pairs[default_cell] = grab_formula(text, m.start() if text[m.start()] == "=" else m.start() + 1)
    return pairs


# ---------------- values ----------------

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?")
_TIME_RE = re.compile(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?")
_EPOCH = datetime.datetime(1899, 12, 30)


def to_serial(v):
    if isinstance(v, datetime.datetime):
        return (v - _EPOCH).total_seconds() / 86400
    if isinstance(v, datetime.date):
        return (datetime.datetime.combine(v, datetime.time()) - _EPOCH).total_seconds() / 86400
    if isinstance(v, datetime.time):
        return (v.hour * 3600 + v.minute * 60 + v.second) / 86400
    return v


def values_equal(got, gold):
    """Strict comparison: numeric gold needs a numeric cell; JSON date strings in gold compare as dates."""
    if isinstance(gold, str) and _DATE_RE.fullmatch(gold.strip()):
        gold = datetime.datetime.fromisoformat(gold.strip())
    elif isinstance(gold, str) and _TIME_RE.fullmatch(gold.strip()):
        gold = datetime.time.fromisoformat(gold.strip())
    if gold is None or (isinstance(gold, str) and gold.strip() == ""):
        return got is None or (isinstance(got, str) and got.strip() == "")
    if isinstance(gold, (datetime.datetime, datetime.date, datetime.time)) or isinstance(got, (datetime.datetime, datetime.date, datetime.time)):
        g, v = to_serial(gold), to_serial(got)
        return isinstance(g, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool) and abs(g - v) < 1e-6
    if isinstance(gold, bool) or isinstance(got, bool):
        return isinstance(gold, bool) and isinstance(got, bool) and gold == got
    if isinstance(gold, (int, float)):
        if not isinstance(got, (int, float)):
            return False
        return abs(gold - got) <= 1e-6 * max(1.0, abs(gold))
    if got is None:
        return False
    return str(got).strip() == str(gold).strip()


def as_cell_value(v):
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return datetime.date.fromisoformat(v)
    return v


# ---------------- ranges & snapshots ----------------

def cells_in(rng):
    from openpyxl.utils import get_column_letter, range_boundaries
    c1, r1, c2, r2 = range_boundaries(rng)
    return [f"{get_column_letter(c)}{r}" for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]


def parse_positions(pos, default_sheet):
    """answer_position like "sheet1'!B2:E10,Summary'!B3" (quotes often broken) -> [(sheet, range)]."""
    out = []
    for part in pos.split(","):
        part = part.strip()
        if not part:
            continue
        if "!" in part:
            sh, rng = part.rsplit("!", 1)
            out.append((sh.strip("'\" "), rng.replace("$", "")))
        else:
            out.append((default_sheet, part.replace("$", "")))
    return out


def resolve_sheet(wb, name):
    if name in wb.sheetnames:
        return name
    low = {s.lower(): s for s in wb.sheetnames}
    return low.get((name or "").lower())


def fmt_val(v, max_chars=40):
    if v is None:
        return ""
    if isinstance(v, float):
        v = round(v, 6)
    if isinstance(v, datetime.datetime) and v.time() == datetime.time(0):
        v = v.date()
    s = str(v).replace("\n", " ").replace("|", "/")
    return s[:max_chars]


def render_grid(ws_vals, rows, cols, ws_formulas=None, title=None):
    from openpyxl.utils import get_column_letter
    lines = [title] if title else []
    lines.append("| row | " + " | ".join(get_column_letter(c) for c in cols) + " |")
    for r in rows:
        cells = []
        for c in cols:
            f = ws_formulas.cell(r, c).value if ws_formulas is not None else None
            if isinstance(f, str) and f.startswith("="):
                cells.append(fmt_val(unxlfn(f), 60))
            else:
                cells.append(fmt_val(ws_vals.cell(r, c).value))
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def apply_fill(ws, cells, formulas, src=None):
    """Write explicit {cell: formula}; remaining cells in `cells` get the first formula translated (Excel-style fill)."""
    from openpyxl.formula.translate import Translator
    mine = {c: f for c, f in formulas.items() if c in cells}
    if not mine:
        return 0
    src, f0 = next(iter(mine.items()))
    n = 0
    for c in cells:
        f = mine.get(c) or Translator(unxlfn(f0), origin=src).translate_formula(c)
        ws[c] = xlfn(f)
        n += 1
    return n
