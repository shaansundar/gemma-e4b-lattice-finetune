"""
01_dataset_v2 — build the v2 SFT mix from the per-source JSONL files in /content/v2/data (rows already in chat format,
with optional "tools" and "enable_thinking"). Quotas cap each source; missing files are skipped with a warning.
Math rows train thinking ON (no system prompt); Excel/agent rows train thinking OFF with their system prompts, which
is what teaches the "thinking for math only" routing.

Usage: python colab/01_dataset_v2.py --out /content/v2/data/sft_mix_v2.jsonl
"""
import argparse, json, os, random
from collections import Counter

DATA = "/content/v2/data"
QUOTAS = {  # file -> (max rows, default source tag)
    "selfdistill_math.jsonl": (3000, "selfdistill"),
    "math_open.jsonl": (800, "math_open"),  # R1-style traces average ~4k tokens: capped to keep Gemma-style traces dominant
    "srl_train.jsonl": (2000, "srl_single"),
    "agent_oracle.jsonl": (1500, "agent_oracle"),
    "agent_selfplay.jsonl": (2000, "agent_selfplay"),
    "excel_train.jsonl": (1200, "excel_synth"),
    "nl2formula.jsonl": (1500, "nl2formula"),
    "finqa_sheet.jsonl": (1000, "finqa_sheet"),
    "toolcall.jsonl": (600, "toolcall"),
    "replay.jsonl": (1000, "replay"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quotas", default=None, help='JSON {file: [max_rows, tag]} replacing the v2 quotas (v2.1 mix)')
    a = ap.parse_args()
    quotas = {k: tuple(v) for k, v in json.loads(a.quotas).items()} if a.quotas else QUOTAS
    rng = random.Random(a.seed)
    mix, counts = [], Counter()
    for fname, (cap, tag) in quotas.items():
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            print(f"WARNING: missing {fname}, skipped")
            continue
        rows = [json.loads(l) for l in open(path)]
        rng.shuffle(rows)
        for r in rows[:cap]:
            r.setdefault("source", tag)
            r.setdefault("enable_thinking", False)
            mix.append({k: r[k] for k in ("messages", "tools", "enable_thinking", "source") if k in r})
            counts[fname] += 1
    rng.shuffle(mix)
    with open(a.out, "w") as f:
        for r in mix:
            f.write(json.dumps(r, default=str) + "\n")
    est = sum(len(json.dumps(r["messages"])) for r in mix) / 3.3  # ~chars per token for this data
    print("MIX ROWS:", len(mix), dict(counts), f"~{est / 1e6:.1f}M tokens (estimate)")


if __name__ == "__main__":
    main()
