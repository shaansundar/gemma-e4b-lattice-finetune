"""
01_dataset — build the SFT mix (Gemma-4 chat format: system/user/assistant). Pilot: --pilot (200 rows). Full: ~8.6k.

Mix (text-only; vision rows not wired yet):
  math 40%            openai/gsm8k train (MIT) + TIGER-Lab/MathInstruct (MIT)
  real formulas 40%   Spreadsheet-RL ExcelForum tasks (CC-BY-SA-4.0) via data/build_srl.py -> srl_train.jsonl
  synthetic 20%       verifiable formula + openpyxl tasks via data/excel_tasks.py -> excel_train.jsonl
Benchmark data never enters training: GSM8K/MATH-500 test splits, SpreadsheetBench-Verified, and the bench seed.
"""
import argparse, json
from datasets import load_dataset, concatenate_datasets, Dataset

SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
MAX_CHARS = 3000  # skip (don't truncate) longer rows so answers are never cut mid-solution


def to_chat(prompt, answer):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]}


def load_gsm8k(n):
    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42).select(range(n))
    return Dataset.from_list([to_chat("Solve step by step: " + r["question"], r["answer"]) for r in ds])


def load_math_instruct(n):
    ds = load_dataset("TIGER-Lab/MathInstruct", split="train").shuffle(seed=42)
    rows = []
    for r in ds:
        instr, out = r.get("instruction") or "", r.get("output") or ""
        # MathInstruct mixes chain-of-thought and program-of-thought; keep CoT so answers are prose math
        if not instr or not out or len(instr) + len(out) > MAX_CHARS or "print(" in out:
            continue
        rows.append(to_chat(instr, out))
        if len(rows) == n:
            break
    return Dataset.from_list(rows)


def load_jsonl(path, n):
    ds = load_dataset("json", data_files=path, split="train")
    ds = ds.remove_columns([c for c in ds.column_names if c != "messages"])
    return ds.shuffle(seed=42).select(range(min(n, len(ds))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--srl", default="/content/data/srl_train.jsonl")
    ap.add_argument("--excel", default="/content/data/excel_train.jsonl")
    ap.add_argument("--out", default="/content/data/sft_mix.jsonl")
    a = ap.parse_args()
    sizes = ({"gsm8k": 40, "math_instruct": 40, "srl": 80, "excel": 40} if a.pilot else
             {"gsm8k": 2000, "math_instruct": 1500, "srl": 3500, "excel": 1600})
    parts = {
        "gsm8k": load_gsm8k(sizes["gsm8k"]),
        "math_instruct": load_math_instruct(sizes["math_instruct"]),
        "srl": load_jsonl(a.srl, sizes["srl"]),
        "excel": load_jsonl(a.excel, sizes["excel"]),
    }
    for k, v in parts.items():
        print(f"  {k}: {len(v)}")
    mix = concatenate_datasets(list(parts.values())).shuffle(seed=42)
    print("MIX ROWS:", len(mix))
    mix.to_json(a.out)
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
