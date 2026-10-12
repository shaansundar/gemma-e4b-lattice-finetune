"""
finqa_to_sheet — financial-table questions as spreadsheet-formula tasks, from bevaya/FinQA (MIT repackaging of FinQA).

Only questions whose evidence is in the table (no text rows) are used. The table is placed on a sheet with numbers
parsed from strings like "$ 6427" or "$ -23158 ( 23158 )"; the gold program (add/subtract/multiply/divide/exp/greater,
table_sum/average/max/min) is compiled into one Excel formula whose numeric arguments point at the table cells they
came from. LibreOffice recalculates it and the row is kept only if the result equals FinQA's executed answer.

Usage: python data/finqa_to_sheet.py --n 1200 --out /content/v2/data/finqa_sheet.jsonl
"""
import argparse, ast, json, os, random, re, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.sheets import recalc

SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
OPS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "^"}
TABLE_OPS = {"table_sum": "SUM", "table_average": "AVERAGE", "table_max": "MAX", "table_min": "MIN"}


def col_letter(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def parse_num(s):
    s = str(s).strip()
    if not s:
        return None
    s = re.sub(r"\(\s*[\d.,]+\s*%?\s*\)", "", s)  # drop the "( 23158 )" duplicate annotations
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def split_args(prog):
    steps = []
    for m in re.finditer(r"(\w+)\(([^()]*)\)", prog):
        steps.append((m.group(1), [x.strip() for x in m.group(2).split(",")]))
    return steps


def compile_program(prog, table, origin_row=1):
    """-> (formula_without_eq, used_cells) or None. Table cell (i, j) lives at row origin_row+i, column j+1."""
    cells = {}
    for i, row in enumerate(table):
        for j, v in enumerate(row):
            if i == 0 or j == 0:
                continue
            x = parse_num(v)
            if x is not None:
                cells.setdefault(x, f"{col_letter(j + 1)}{origin_row + i}")
    labels = {str(row[0]).strip().lower(): origin_row + i for i, row in enumerate(table) if i > 0}
    exprs, used = [], 0

    def arg(x):
        nonlocal used
        if x.startswith("#"):
            return exprs[int(x[1:])]
        if x.startswith("const_"):
            c = x[len("const_"):]
            return "-1" if c == "m1" else c
        v = parse_num(x)
        if v is None:
            return None
        if v in cells:
            used += 1
            return cells[v]
        return None  # number not in the table -> skip question (text evidence)

    for op, args in split_args(prog):
        if op in OPS and len(args) == 2:
            a1, a2 = arg(args[0]), arg(args[1])
            if a1 is None or a2 is None:
                return None
            exprs.append(f"({a1}{OPS[op]}{a2})")
        elif op == "greater" and len(args) == 2:
            a1, a2 = arg(args[0]), arg(args[1])
            if a1 is None or a2 is None:
                return None
            exprs.append(f'IF({a1}>{a2},"yes","no")')
        elif op in TABLE_OPS:
            r = labels.get(args[0].strip().lower())
            if r is None:
                return None
            last = col_letter(len(table[0]))
            exprs.append(f"{TABLE_OPS[op]}(B{r}:{last}{r})")
            used += 1
        else:
            return None
    if not exprs or used == 0:
        return None
    f = exprs[-1]
    return (f[1:-1] if f.startswith("(") and f.endswith(")") and f.count("(") == 1 else f), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from openpyxl import Workbook, load_workbook
    ds = load_dataset("bevaya/FinQA", split="train")
    wd = tempfile.mkdtemp()
    cands = []
    for k, r in enumerate(ds):
        if str(r.get("ann_text_rows", "[]")).strip() not in ("[]", ""):
            continue
        table = ast.literal_eval(r["table"]) if isinstance(r["table"], str) else r["table"]
        if not table or len(table) > 30:
            continue
        comp = compile_program(r["program"], table)
        if comp is None:
            continue
        formula = "=" + comp[0]
        gold = str(r["exe_ans"]).strip().lower()
        wb = Workbook()
        ws = wb.active
        ws.title = "Financials"
        for i, row in enumerate(table, start=1):
            for j, v in enumerate(row, start=1):
                x = parse_num(v) if (i > 1 and j > 1) else None
                ws.cell(i, j, x if x is not None else (str(v)[:80] or None))
        tgt = f"B{len(table) + 2}"
        ws[tgt] = formula
        p = os.path.join(wd, f"f{k}.xlsx")
        wb.save(p)
        cands.append({"p": p, "table": table, "q": r["question"], "formula": formula, "target": tgt, "gold": gold})
    st = recalc([c["p"] for c in cands])
    ok = []
    for c in cands:
        if not st.get(c["p"]):
            continue
        v = load_workbook(c["p"], data_only=True)["Financials"][c["target"]].value
        g = c["gold"]
        if g in ("yes", "no"):
            good = isinstance(v, str) and v.lower() == g
        else:
            try:
                gv = float(g)
                good = isinstance(v, (int, float)) and abs(v - gv) <= 1e-4 * max(1.0, abs(gv))
            except ValueError:
                good = False
        if good:
            c["value"] = v
            ok.append(c)
    print(f"verified {len(ok)}/{len(cands)} compiled programs", flush=True)
    random.Random(0).shuffle(ok)
    with open(a.out, "w") as f:
        for c in ok[: a.n]:
            grid = ["| row | " + " | ".join(col_letter(j + 1) for j in range(len(c["table"][0]))) + " |"]
            for i, row in enumerate(c["table"], start=1):
                grid.append(f"| {i} | " + " | ".join(str(v).replace("|", "/")[:50] for v in row) + " |")
            prompt = (f"Sheet 'Financials' (numbers in the cells are stored as plain values):\n" + "\n".join(grid) +
                      f"\n\nQuestion: {c['q']}\nWrite the formula for cell {c['target']} that computes the answer from the table cells. "
                      f"Answer as `{c['target']}: =FORMULA`, then one short line of explanation.")
            answer = f"{c['target']}: {c['formula']}\nReferences the table cells directly (result {round(c['value'], 4) if isinstance(c['value'], float) else c['value']})."
            f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                                             {"role": "assistant", "content": answer}], "source": "finqa_sheet"}) + "\n")
    print("wrote", min(len(ok), a.n), "rows")


if __name__ == "__main__":
    main()
