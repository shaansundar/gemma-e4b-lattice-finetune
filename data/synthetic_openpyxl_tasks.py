"""
Synthetic openpyxl / chart / VBA-preserve tasks for Gemma-4-E4B SFT.
xlsx-skill safe: eval-subset uses only LibreOffice-evaluable formulas.
Training may include modern Excel (XLOOKUP/LET/LAMBDA) with tag modern:true,
but eval harness must skip recalc for those and check by string-match instead.

Generates JSONL: {"messages": [...], "meta": {...}}
Usage (Colab):
  python data/synthetic_openpyxl_tasks.py --n 2000 --out /content/data/synth_openpyxl.jsonl
"""
import argparse, json, random

# LibreOffice-safe formulas for recalc-verified eval
SAFE_TASKS = [
    ("Sum with SUM", "=SUM(B2:B9)", "Write B10 as =SUM(B2:B9), not a hardcoded total."),
    ("Conditional sum", "=SUMIFS(C2:C100,A2:A100,\">=2024\",B2:B100,\"East\")", "Use SUMIFS with two criteria."),
    ("Lookup INDEX/MATCH", "=INDEX(C2:C100,MATCH(E2,A2:A100,0))", "No XLOOKUP here — INDEX+MATCH for LibreOffice compat."),
    ("Error guard", "=IFERROR(VLOOKUP(A2,Lookup!$A:$B,2,FALSE),\"Missing\")", "Wrap lookup in IFERROR."),
    ("Weighted avg", "=SUMPRODUCT(B2:B9,C2:C9)/SUM(C2:C9)", "SUMPRODUCT weighted average."),
    ("Cross-sheet link", "='Assumptions Inputs'!$B$5*(1+$B$6)", "Quote sheet with space, reference assumption cell."),
]

MODERN_TASKS = [
    ("XLOOKUP modern", "=XLOOKUP(E2,A2:A100,C2:C100,\"Missing\",0)", "Modern Excel only — tag modern:true, skip LibreOffice recalc."),
    ("LET modern", "=LET(r,B2:B9,SUM(r)/COUNT(r))", "Modern LET — string-match eval only."),
    ("TEXTJOIN modern", "=_xlfn.TEXTJOIN(\", \",TRUE,A2:A9)", "Needs _xlfn. prefix in openpyxl XML."),
]

CODE_TASKS = [
    "Write openpyxl Python that creates workbook with Sheet 'Sales', headers Date/Region/Amount, 50 rows, Amount as $#,##0, total row with =SUM formula (not hardcoded), freeze panes, autofilter, save to /tmp/sales.xlsx.",
    "Write openpyxl Python that reads input.xlsx read_only, copies values (data_only two-pass pattern), adds BarChart on summary sheet, preserves VBA with keep_vba=True for .xlsm, saves output.xlsx. Never save over data_only workbook.",
    "Write openpyxl Python that chunks a 1M-row CSV with pandas chunksize=100000, aggregates by group with SUMPRODUCT-equivalent, streams rows to .xlsx without RAM blowup.",
    "Write VBA snippet that refreshes PivotTable + preserves macros note: openpyxl keep_vba preserves but cannot execute VBA — document this.",
]

CHART_TASKS = [
    "Given monthly revenue table, choose BarChart vs LineChart, justify, emit openpyxl BarChart code with titles, axis labels, style 10.",
    "Given screenshot table PNG (vision input), reconstruct cells A1:D20, then emit =SUM and =SUMIFS formulas + BarChart.",
]

def make_sample(i):
    kind = random.choice(["safe", "modern", "code", "chart"])
    if kind == "safe":
        name, formula, hint = random.choice(SAFE_TASKS)
        user = f"Task {i} [{name}]: table in A1:C100. {hint} Emit formula only plus one-line explanation."
        asst = f"{formula}\n# {hint}"
        modern = False
    elif kind == "modern":
        name, formula, hint = random.choice(MODERN_TASKS)
        user = f"Task {i} [{name}] (real Excel, not LibreOffice): {hint} Emit formula."
        asst = f"{formula}\n# {hint}"
        modern = True
    elif kind == "code":
        user = f"Task {i} [openpyxl]: {random.choice(CODE_TASKS)}"
        asst = "import openpyxl\nfrom openpyxl import Workbook\n# See full solution pattern in colab/03_eval.py harness\nwb = Workbook(); ws = wb.active; ws.title = 'Sales'\nws['B10'] = '=SUM(B2:B9)'  # formula, never hardcoded\nwb.save('/tmp/out.xlsx')"
        modern = False
    else:
        user = f"Task {i} [chart/vision]: {random.choice(CHART_TASKS)} Image before text."
        asst = "IMAGE-FIRST: [chart PNG] -> reconstruct table -> formulas -> openpyxl chart code. Use Arial, $#,##0, percents as fractions."
        modern = False
    return {
        "messages": [
            {"role": "system", "content": "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe eval; tag modern Excel separately. Arial, $#,##0, percents as fractions."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst},
        ],
        "meta": {"kind": kind, "modern": modern, "recalc_safe": kind in ("safe", "code")},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="synth_openpyxl.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    with open(a.out, "w") as f:
        for i in range(a.n):
            f.write(json.dumps(make_sample(i)) + "\n")
    print(f"Wrote {a.n} to {a.out}")

if __name__ == "__main__":
    main()
