"""
build_mix — assemble the Lattice training files from the generator outputs (all rows already verified on Lattice).

- Every row gets the current in-app tool list (lattice_harness/assistant_tools.json), so a tool-list change never needs
  the generators re-run (generators only use tools that stay in the list).
- Old guardrail rows from gen_howto's full run are replaced by train_risky.jsonl (file commands via execute_command).
- Caps keep the mix inside the training budget; ExcelForum (real workbooks, longest rows) is capped hardest.

Writes lattice_mix.jsonl (all Lattice rows, shuffled) plus a manifest with counts and an approximate token estimate.
Usage: python data/lattice/build_mix.py --data ~/data/lattice-train/out --out ~/data/lattice-train/out/lattice_mix.jsonl
"""
import argparse, json, os, random, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lattice_harness.prompt import TOOLS, system_message

CAPS = {  # file -> max rows
    "train_commands.jsonl": 1500,
    "train_lookup.jsonl": 160,
    "train_sheet_qa.jsonl": 800,
    "train_howto.jsonl": 600,       # menu, docs, scripts (its old guardrail rows are dropped)
    "train_risky.jsonl": 100,
    "train_excelforum.jsonl": 1000,
}
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/data/lattice-train/out"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    mix, counts, chars = [], Counter(), 0
    for fname, cap in CAPS.items():
        path = os.path.join(a.data, fname)
        if not os.path.exists(path):
            print("WARNING: missing", fname)
            continue
        rows = [json.loads(l) for l in open(path)]
        if fname == "train_howto.jsonl":
            rows = [r for r in rows if not r["source"].startswith("lattice_guard")]
        bad = [r for r in rows if any(tc["function"]["name"] not in TOOL_NAMES
                                      for m in r["messages"] if m.get("tool_calls") for tc in m["tool_calls"])]
        if bad:
            print(f"WARNING: {fname}: {len(bad)} rows call tools outside the in-app list; dropped")
            rows = [r for r in rows if r not in bad]
        rng.shuffle(rows)
        for r in rows[:cap]:
            r.pop("tools", None)  # the tool list lives in the system prompt (no native declarations)
            r["messages"][0] = system_message()
            mix.append(r)
            counts[r["source"].split(".")[0]] += 1
            chars += len(json.dumps(r["messages"]))
    rng.shuffle(mix)
    with open(a.out, "w") as f:
        for r in mix:
            f.write(json.dumps(r, default=str) + "\n")
    est = chars / 3.4  # messages include the system prompt (with the tool list) in every row
    manifest = {"rows": len(mix), "by_source": dict(counts), "approx_tokens_M": round(est / 1e6, 2)}
    json.dump(manifest, open(a.out.replace(".jsonl", ".manifest.json"), "w"), indent=1)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
