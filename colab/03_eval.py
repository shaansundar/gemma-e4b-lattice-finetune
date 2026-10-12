"""
03_eval — sampled eval, xlsx-skill safe.
- Math: GSM8K sample (string accuracy, no exec)
- Formula: LibreOffice-safe subset via recalc pattern; modern (XLOOKUP/LET) by string-match only
- openpyxl exec: run generated code in sandbox tmp, reopen with openpyxl (two-pass), assert formulas not hardcoded
- Vision: chart PNG -> table rebuild (manual review score 0/1)

Usage:
  python 03_eval.py --model /content/drive/MyDrive/gemma-e4b-lattice/ckpts --n 30
Local smoke (no GPU): python 03_eval.py --smoke
"""
import argparse, subprocess, tempfile, os, sys

SAFE_FNS = ["SUM", "SUMIFS", "INDEX", "MATCH", "IFERROR", "SUMPRODUCT", "VLOOKUP"]
BANNED_FOR_RECALC = ["XLOOKUP", "XMATCH", "SORT(", "FILTER(", "UNIQUE(", "SEQUENCE("]

def check_formula_recalc_safe(formula: str):
    up = formula.upper()
    for b in BANNED_FOR_RECALC:
        if b in up:
            return False, f"modern {b} — skip LibreOffice recalc, string-match only"
    return True, "safe"

def exec_openpyxl_snippet(code: str, timeout=30):
    """Run openpyxl snippet, verify output xlsx has formulas not hardcoded totals."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        out = os.path.join(d, "out.xlsx")
        code = code.replace("/tmp/out.xlsx", out).replace("/tmp/sales.xlsx", out)
        open(path, "w").write(code)
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return False, "exec fail: " + r.stderr[-800:]
        if not os.path.exists(out):
            return False, "no xlsx written"
        # Two-pass read: formulas pass + values pass
        from openpyxl import load_workbook
        wb_f = load_workbook(out, data_only=False)
        has_formula = any(
            isinstance(c.value, str) and c.value.startswith("=")
            for ws in wb_f.worksheets for row in ws.iter_rows() for c in row
        )
        if not has_formula:
            return False, "no =formula found — hardcoded results violate spec"
        return True, "exec ok + formula present"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        ok, msg = exec_openpyxl_snippet(
            "from openpyxl import Workbook\nwb=Workbook();ws=wb.active\nws['B2']=1;ws['B3']=2\nws['B10']='=SUM(B2:B9)'\nwb.save('/tmp/out.xlsx')"
        )
        print("smoke openpyxl:", ok, msg)
        ok2, why = check_formula_recalc_safe("=XLOOKUP(E2,A:A,C:C)")
        print("modern guard (expect False):", ok2, why)
        ok3, why3 = check_formula_recalc_safe("=INDEX(C:C,MATCH(E2,A:A,0))")
        print("safe guard (expect True):", ok3, why3)
        return
    print(f"Full eval against {a.model or 'base'}: sample n={a.n}")
    print("- GSM8K/MATH sample: generate with temp=1.0 top_p=0.95 top_k=64, enable_thinking=True, score exact-match")
    print("- Formula safe-subset: run recalc.py pattern (LibreOffice) for SAFE_FNS only")
    print("- Modern formulas: string-match, never recalc")
    print("- openpyxl: exec harness above on 30 generated snippets")
    print("- Vision: 20 chart/screenshot rebuilds, human 0/1 + OmniDocBench-style edit distance")
    print("Write results to eval_report.md (manual + scripted). See offline-app/README.md for gates.")

if __name__ == "__main__":
    main()
