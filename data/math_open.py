"""
math_open — verified long-CoT math rows from open datasets, in Gemma-4 thinking format:
  {"messages": [user(problem + boxed instruction), assistant{reasoning_content: <think> text, content: final answer}],
   "enable_thinking": true, "source": ...}

Sources (licenses checked 2026-10-11): zwhe99/DeepMath-103K (MIT), open-r1/OpenR1-Math-220k (Apache-2.0),
nvidia/OpenMathReasoning `cot` (CC-BY-4.0). Filters: the trace must be closed (<think>...</think>), the final answer
must math-verify against the gold answer, the rendered row must fit --max-tokens, and the problem must pass
benchmark decontamination. Shortest passing trace per problem is kept (shorter thinking = cheaper training and
faster answers in the offline app).

Usage: python data/math_open.py --out /content/v2/data/math_open.jsonl --n-deepmath 1500 --n-openr1 1200 --n-omr 600
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.mathscore import MATH_PROMPT, math_equal
from data.decontam import benchmark_decontaminator

MODEL_ID = "google/gemma-4-E4B-it"


def split_r1(text):
    if "<think>" not in text or "</think>" not in text:
        return None
    thought = text.split("<think>", 1)[1].split("</think>", 1)[0].strip()
    final = text.split("</think>", 1)[1].strip()
    if not thought or "\\boxed" not in final:
        return None
    return thought, final


def make_row(problem, thought, final, source):
    return {"messages": [{"role": "user", "content": MATH_PROMPT.format(problem=problem.strip())},
                         {"role": "assistant", "reasoning_content": thought, "content": final}],
            "enable_thinking": True, "source": source}


def best_trace(tok, problem, gold, candidates, max_tokens):
    """Shortest candidate whose final answer verifies and whose row fits the token budget."""
    ok = []
    for c in candidates:
        parts = split_r1(c)
        if not parts:
            continue
        thought, final = parts
        if not math_equal(final, gold)["ok"]:
            continue
        n = len(tok(problem + thought + final, add_special_tokens=False)["input_ids"]) + 64
        if n <= max_tokens:
            ok.append((n, thought, final))
    return min(ok) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-deepmath", type=int, default=1500)
    ap.add_argument("--n-openr1", type=int, default=1200)
    ap.add_argument("--n-omr", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = benchmark_decontaminator(include_spreadsheets=False)
    rng = random.Random(a.seed)
    rows, stats = [], {}

    def take(name, it, n, get):
        kept = contam = scanned = 0
        for r in it:
            if kept >= n:
                break
            scanned += 1
            problem, gold, cands = get(r)
            if not problem or not gold or not cands:
                continue
            if dec.hit(problem):
                contam += 1
                continue
            best = best_trace(tok, problem, gold, cands, a.max_tokens)
            if best:
                rows.append(make_row(problem, best[1], best[2], name))
                kept += 1
        stats[name] = {"scanned": scanned, "kept": kept, "contaminated": contam}
        print(name, stats[name], flush=True)

    # DeepMath: difficulty >= 4 (MATH-500-like and harder), three R1 solutions each
    dm = load_dataset("zwhe99/DeepMath-103K", split="train").shuffle(seed=a.seed)
    dm = dm.filter(lambda r: float(r["difficulty"]) >= 4.0)
    take("deepmath", dm, a.n_deepmath, lambda r: (r["question"], r["final_answer"],
                                                  [r["r1_solution_1"], r["r1_solution_2"], r["r1_solution_3"]]))
    # OpenR1-Math default split: keep generations that math-verify marked correct and finished cleanly
    o1 = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train").shuffle(seed=a.seed)

    def g_o1(r):
        cands = [g for g, ok, fin in zip(r["generations"], r["correctness_math_verify"] or [], r["finish_reasons"] or [None] * 9)
                 if ok and fin in (None, "stop")]
        return r["problem"], r["answer"], cands
    take("openr1", o1, a.n_openr1, g_o1)
    # OpenMathReasoning cot split (very large): stream and keep answer-extracted problems
    omr = load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True).shuffle(seed=a.seed, buffer_size=20000)
    take("openmathreasoning", (r for r in omr if r.get("problem_type") == "has_answer_extracted"), a.n_omr,
         lambda r: (r["problem"], r["expected_answer"], [r["generated_solution"]]))
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(stats, open(a.out + ".stats.json", "w"), indent=1)
    print("wrote", len(rows), "rows to", a.out)


if __name__ == "__main__":
    main()
