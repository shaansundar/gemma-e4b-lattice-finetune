"""
final_mix — training file for one tier: the verified Lattice mix + math replay (thinking traces) + general replay.

Usage: python data/lattice/final_mix.py --lattice lattice_mix.jsonl --math math_e4b.jsonl --replay replay_e4b.jsonl \
           --n-math 600 --n-replay 300 --out mix_e4b.jsonl
"""
import argparse, json, random
from collections import Counter


def load(path, n, rng):
    try:
        rows = [json.loads(l) for l in open(path)]
    except FileNotFoundError:
        print("WARNING: missing", path)
        return []
    rng.shuffle(rows)
    return rows[:n] if n >= 0 else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", required=True)
    ap.add_argument("--math", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--n-math", type=int, default=600)
    ap.add_argument("--n-replay", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = load(a.lattice, -1, rng) + load(a.math, a.n_math, rng) + load(a.replay, a.n_replay, rng)
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            r.setdefault("enable_thinking", False)
            f.write(json.dumps({k: r[k] for k in ("messages", "tools", "enable_thinking", "source") if k in r}, default=str) + "\n")
    print("MIX", len(rows), dict(Counter(r.get("source", "?").split(".")[0] for r in rows)))


if __name__ == "__main__":
    main()
