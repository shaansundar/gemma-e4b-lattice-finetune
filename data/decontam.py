"""
Benchmark decontamination: a training text is dropped if it shares any 13-gram (lowercased alphanumeric tokens)
with a benchmark text; texts shorter than 13 tokens must not match a benchmark text exactly.

Benchmarks covered: GSM8K test, all of MATH test (EleutherAI/hendrycks_math, every subject; MATH-500 is a subset),
MATH-500, and every SpreadsheetBench / SpreadsheetBench-Verified instruction in the Spreadsheet-RL archive.
The synthetic Excel bench is disjoint by construction (different seed + held-out families), so it is not n-gram
matched (template phrasing would collide with every synthetic training row).
"""
import glob, json, os, re

N = 13
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]


def tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class Decontaminator:
    def __init__(self, n=N):
        self.n, self.grams, self.short, self.sources = n, set(), set(), {}

    def add(self, text, source="?"):
        t = tokens(text)
        if len(t) < self.n:
            self.short.add(" ".join(t))
        else:
            for i in range(len(t) - self.n + 1):
                self.grams.add(hash(" ".join(t[i:i + self.n])))
        self.sources[source] = self.sources.get(source, 0) + 1

    def hit(self, text):
        t = tokens(text)
        if len(t) < self.n:
            return " ".join(t) in self.short
        return any(hash(" ".join(t[i:i + self.n])) in self.grams for i in range(len(t) - self.n + 1))


def benchmark_decontaminator(srl_root="/content/srl", include_spreadsheets=True):
    from datasets import load_dataset
    d = Decontaminator()
    for r in load_dataset("openai/gsm8k", "main", split="test"):
        d.add(r["question"], "gsm8k_test")
    for subj in MATH_SUBJECTS:
        for r in load_dataset("EleutherAI/hendrycks_math", subj, split="test"):
            d.add(r["problem"], "math_test")
    for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        d.add(r["problem"], "math500")
    if include_spreadsheets:
        for pat in ("spreadsheetbench/spreadsheet/*/instruction.json", "spreadsheetbench_verified/spreadsheet/*/instruction.json"):
            for f in glob.glob(os.path.join(srl_root, pat)):
                d.add(json.load(open(f)).get("instruction", ""), "spreadsheetbench")
    print("decontaminator:", d.sources, "grams", len(d.grams), flush=True)
    return d
