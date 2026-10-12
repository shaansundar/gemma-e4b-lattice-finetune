"""
build_srl — turn Spreadsheet-RL workbooks (CC-BY-SA-4.0) into formula SFT rows + a real-world benchmark.

Spreadsheet-RL ships RL prompts without text answers; the gold lives in target.xlsx. For each task we:
  - read the gold formulas at answer_position from target.xlsx
  - render a compact snapshot of the input workbook (cells the gold formula references + headers)
  - emit an answer "B2: =...  / Fill B2 down to B40." (fill detected via openpyxl Translator)
excelforum/*                  -> train rows (chat JSONL)
spreadsheetbench_verified/*   -> benchmark rows (prompt + gold cell values + input workbook path)
Train rows that near-duplicate a benchmark instruction are dropped (ExcelForum is a SpreadsheetBench source).

Usage:
  python data/build_srl.py --root /content/srl --train-out /content/data/srl_train.jsonl \
      --bench-out /content/data/bench_srl_raw.jsonl
"""
import argparse, datetime, glob, json, os, random, re, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.splits import is_dev
from openpyxl import load_workbook
from openpyxl.formula.translate import Translator
from openpyxl.utils import get_column_letter, column_index_from_string, range_boundaries

SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
VOLATILE = re.compile(r"\b(TODAY|NOW|RAND|RANDBETWEEN|RANDARRAY|CELL|INFO)\s*\(", re.I)
REF = re.compile(r"(?:(?:'([^']+)'|([A-Za-z0-9_\.]+))!)?\$?([A-Z]{1,3})\$?(\d+)(?::\$?([A-Z]{1,3})\$?(\d+))?")
MAX_SNAPSHOT_ROWS, MAX_SNAPSHOT_COLS, MAX_CELL_CHARS = 14, 12, 40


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


def formula_text(v):
    if v is None:
        return None
    if hasattr(v, "text"):  # ArrayFormula
        return v.text if str(v.text).startswith("=") else "=" + str(v.text)
    return v if isinstance(v, str) and v.startswith("=") else None


def cells_in(ws, rng):
    c1, r1, c2, r2 = range_boundaries(rng)
    return [f"{get_column_letter(c)}{r}" for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]


def resolve_sheet(wb, name):
    if name in wb.sheetnames:
        return name
    low = {s.lower(): s for s in wb.sheetnames}
    return low.get(name.lower())


def build_answer(ws_f, rng):
    """Return answer lines for one target range, or None when gold isn't a clean formula answer."""
    cells = cells_in(ws_f, rng)
    if len(cells) > 400:
        return None
    formulas = {c: formula_text(ws_f[c].value) for c in cells}
    if not any(formulas.values()) or any(f and VOLATILE.search(f) for f in formulas.values()):
        return None
    first = next(c for c in cells if formulas[c])
    origin = formulas[first]
    if len(origin) > 400:
        return None
    filled = all(
        formulas[c] is None or Translator(origin, origin=first).translate_formula(c) == formulas[c]
        for c in cells
    )
    if filled:
        lines = [f"{first}: {origin}"]
        if len(cells) > 1:
            lines.append(f"Fill {first} to {cells[-1]} (range {rng}).")
        return lines
    explicit = [(c, f) for c, f in formulas.items() if f]
    if len(explicit) > 6:
        return None
    return [f"{c}: {f}" for c, f in explicit]


def fmt_val(v):
    if v is None:
        return ""
    if isinstance(v, float):
        v = round(v, 6)
    if isinstance(v, datetime.datetime) and v.time() == datetime.time(0):
        v = v.date()
    s = str(v).replace("\n", " ").replace("|", "/")
    return s[:MAX_CELL_CHARS]


def snapshot(wb_v, sheet, refs, target_rng):
    """Render a compact grid of the cells the answer depends on (header rows + first rows)."""
    ws = wb_v[sheet]
    cols, rows = set(), set()
    for c1, r1, c2, r2 in refs + [range_boundaries(target_rng)]:
        cols.update(range(c1, min(c2, c1 + MAX_SNAPSHOT_COLS) + 1))
        rows.update(range(r1, min(r2, r1 + 6) + 1))
    rows.update({1, 2})
    cols = sorted(cols)[:MAX_SNAPSHOT_COLS]
    rows = sorted(r for r in rows if r <= max(ws.max_row, 2))[:MAX_SNAPSHOT_ROWS]
    head = "| row | " + " | ".join(get_column_letter(c) for c in cols) + " |"
    lines = [f"Sheet '{sheet}' (used range {ws.dimensions}):", head]
    for r in rows:
        lines.append(f"| {r} | " + " | ".join(fmt_val(ws.cell(r, c).value) for c in cols) + " |")
    return "\n".join(lines)


def refs_by_sheet(formulas, default_sheet, wb):
    out = {}
    for f in formulas:
        for m in REF.finditer(f):
            sh = resolve_sheet(wb, m.group(1) or m.group(2) or default_sheet) or default_sheet
            c1, r1 = column_index_from_string(m.group(3)), int(m.group(4))
            c2 = column_index_from_string(m.group(5)) if m.group(5) else c1
            r2 = int(m.group(6)) if m.group(6) else r1
            out.setdefault(sh, []).append((c1, r1, c2, r2))
    return out


def convert(task_dir, root):
    ins = json.load(open(os.path.join(task_dir, "instruction.json")))
    wb_f = load_workbook(os.path.join(task_dir, "target.xlsx"), data_only=False)
    wb_gold = load_workbook(os.path.join(task_dir, "target.xlsx"), data_only=True)
    wb_in = load_workbook(os.path.join(task_dir, "input.xlsx"), data_only=True)
    default = wb_f.active.title
    answer, gold, targets, all_f = [], {}, [], []
    for sh, rng in parse_positions(ins["answer_position"], default):
        sh = resolve_sheet(wb_f, sh)
        if not sh or sh not in wb_in.sheetnames:
            return None
        lines = build_answer(wb_f[sh], rng)
        if not lines:
            return None
        answer += lines
        targets.append((sh, rng))
        for c in cells_in(wb_f[sh], rng):
            gold[f"{sh}!{c}"] = wb_gold[sh][c].value
            f = formula_text(wb_f[sh][c].value)
            if f:
                all_f.append(f)
    refs = refs_by_sheet(all_f[:20], targets[0][0], wb_in)
    snap_sheets = list(dict.fromkeys([t[0] for t in targets] + list(refs)))[:3]
    snaps = [snapshot(wb_in, s, refs.get(s, []), next((r for t, r in targets if t == s), "A1"))
             for s in snap_sheets if s in wb_in.sheetnames]
    target_txt = ", ".join(f"'{s}'!{r}" for s, r in targets)
    prompt = (f"{ins['instruction'].strip()[:2500]}\n\nWorkbook snapshot (values):\n" + "\n\n".join(snaps) +
              f"\n\nTarget range(s): {target_txt}\n"
              "Answer with the formula for the first target cell as `CELL: =FORMULA`, then how to fill it.")
    return {
        "id": os.path.relpath(task_dir, root), "instruction": ins["instruction"], "prompt": prompt,
        "answer": "\n".join(answer), "targets": targets, "gold": gold,
        "input_path": os.path.relpath(os.path.join(task_dir, "input.xlsx"), root),
    }


def safe_convert(task_dir, root):
    try:
        return convert(task_dir, root)
    except Exception:
        return None


def shingles(text, n=3):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="extracted spreadsheets.zip")
    ap.add_argument("--train-out", required=True)
    ap.add_argument("--bench-out", required=True)
    ap.add_argument("--max-train", type=int, default=100000)
    ap.add_argument("--records-out", default=None, help="full train records (targets, gold, formulas) for agent data")
    ap.add_argument("--dev-out", default=None, help="held-out ExcelForum dev records (checkpoint selection only)")
    a = ap.parse_args()

    def run(pattern):
        dirs = sorted(glob.glob(os.path.join(a.root, pattern)))
        with Pool() as pool:
            results = pool.starmap(safe_convert, [(d, a.root) for d in dirs], chunksize=16)
        rows = [r for r in results if r]
        print(f"{pattern}: kept {len(rows)} skipped {len(dirs) - len(rows)}")
        return rows

    bench = run("spreadsheetbench_verified/spreadsheet/*")
    with open(a.bench_out, "w") as f:
        for r in bench:
            f.write(json.dumps(r, default=str) + "\n")

    bench_sh = [shingles(r["instruction"]) for r in bench]
    train, dev, dup = [], [], 0
    for r in run("excelforum/*/*"):
        s = shingles(r["instruction"])
        if any(len(s & b) / max(1, len(s | b)) > 0.5 for b in bench_sh):
            dup += 1
            continue
        (dev if is_dev(r["id"]) else train).append(r)
    random.Random(0).shuffle(train)
    train = train[: a.max_train]
    print(f"train after dedupe: {len(train)} (dropped {dup} near-duplicates of benchmark; {len(dev)} held out as dev)")
    for path, recs in ((a.records_out, train), (a.dev_out, dev)):
        if path:
            with open(path, "w") as f:
                for r in recs:
                    f.write(json.dumps(r, default=str) + "\n")
    with open(a.train_out, "w") as f:
        for r in train:
            f.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["answer"]},
            ]}) + "\n")


if __name__ == "__main__":
    main()
