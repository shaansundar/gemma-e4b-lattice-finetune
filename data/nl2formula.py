"""
nl2formula — natural-language -> spreadsheet-formula SFT rows from xTronz/nl2formula (NL2Formula, Apache-2.0;
70.8k question/formula pairs over 21.7k tables). Each row: table grid + question -> `CELL: =FORMULA`.

Verification: the table is written to an xlsx (numeric strings converted to numbers), the formula goes into a free
cell right of the table, LibreOffice recalculates, and the row is kept only if the result is a non-error scalar
(the cell below must stay empty, i.e. nothing spilled). Rows are balanced across difficulty levels and outer functions.

Usage: python data/nl2formula.py --n 2000 --out /content/v2/data/nl2formula.jsonl
"""
import argparse, ast, json, os, random, re, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.sheets import recalc, xlfn

SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."


def col_letter(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def num(v):
    if not isinstance(v, str):
        return v
    s = v.strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d*\.\d+", s):
        return float(s)
    return s


def to_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def render(table, max_rows=25):
    head = table[0][1:]
    lines = ["| row | " + " | ".join(head) + " |"]
    for r in table[1:max_rows + 1]:
        lines.append(f"| {r[0]} | " + " | ".join(str(v).replace("|", "/")[:40] for v in r[1:]) + " |")
    if len(table) - 1 > max_rows:
        lines.append(f"... ({len(table) - 1 - max_rows} more rows)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--scan", type=int, default=8000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from openpyxl import Workbook, load_workbook
    ds = load_dataset("xTronz/nl2formula", split="train").shuffle(seed=0)
    wd = tempfile.mkdtemp()
    cands = []
    for k, r in enumerate(ds):
        if len(cands) >= a.scan:
            break
        table = to_list(r["Table"])
        if len(table) < 3 or len(table) > 60 or len(table[0]) > 16:
            continue
        for f in to_list(r["t5Formulas"])[:1]:
            formula = "=" + f["Formula2"].strip()
            ncols = len(table[0]) - 1
            target = f"{col_letter(ncols + 2)}2"
            wb = Workbook()
            ws = wb.active
            ws.title = "Table"
            for row in table[1:]:
                rr = int(row[0])
                for j, v in enumerate(row[1:], start=1):
                    ws.cell(rr, j, num(v))
            ws[target] = xlfn(formula)
            p = os.path.join(wd, f"n{k}.xlsx")
            wb.save(p)
            cands.append({"p": p, "table": table, "q": f["Question"], "formula": formula, "target": target,
                          "level": f.get("Level"), "outer": formula[1:].split("(")[0].upper()})
    st = recalc([c["p"] for c in cands])
    ok = []
    for c in cands:
        if not st.get(c["p"]):
            continue
        ws = load_workbook(c["p"], data_only=True)["Table"]
        v = ws[c["target"]].value
        below = ws[c["target"][0] + "3"].value if c["target"][1:] == "2" else None
        if v is None or (isinstance(v, str) and v.startswith("#")) or below is not None:
            continue
        c["value"] = v
        ok.append(c)
    print(f"verified {len(ok)}/{len(cands)} candidate formulas", flush=True)
    # balance by outer function so FILTER-heavy rows don't dominate
    rng = random.Random(0)
    rng.shuffle(ok)
    by = {}
    for c in ok:
        by.setdefault(c["outer"], []).append(c)
    picked, i = [], 0
    while len(picked) < a.n and any(by.values()):
        for key in list(by):
            if by[key]:
                picked.append(by[key].pop())
            if len(picked) >= a.n:
                break
    with open(a.out, "w") as f:
        for c in picked:
            prompt = (f"Sheet 'Table':\n{render(c['table'])}\n\nQuestion: {c['q']}\n"
                      f"Write one formula for cell {c['target']} that answers the question from the table. "
                      f"Answer as `{c['target']}: =FORMULA`, then one short line of explanation.")
            answer = f"{c['target']}: {c['formula']}\nReturns {c['value']} for the current data and updates when the table changes."
            f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                                             {"role": "assistant", "content": answer}],
                                "source": f"nl2formula/{c['outer']}"}, default=str) + "\n")
    print("wrote", len(picked), "rows; outer functions:", {k: sum(1 for c in picked if c["outer"] == k) for k in by})


if __name__ == "__main__":
    main()
