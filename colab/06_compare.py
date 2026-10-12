"""
06_compare (v2 harness) — compare benchmark reports (e.g. base, v1, v2) suite by suite.

- Refuses to compare a suite whose pinned item-set hash (set_sha) or item count differs between reports.
- A suite missing from some labels (e.g. full SpreadsheetBench not run for v1) is still compared across the labels
  that have it, as long as the first label does; missing cells show "—".
- Accuracy with a 95% interval (normal approx. over items; pass@1 items with k samples count their mean).
- Paired-bootstrap 95% interval for each difference vs the first label (same items, 2,000 resamples).
- Writes bench_v2/summary.json (compact numbers for the README/CSV/chart) and summary.md.

Usage: python colab/06_compare.py --labels base,v1,v2
"""
import argparse, gzip, json, math, os, random

OUT_DIR = "/content/drive/MyDrive/gemma-e4b-lattice/bench_v2"
NAMES = {
    "gsm8k_think": "Math · GSM8K (thinking)", "gsm8k_nothink": "Math · GSM8K (no thinking)",
    "math500_think": "Math · MATH-500 (thinking)", "math500_nothink": "Math · MATH-500 (no thinking)",
    "sb_agentic": "Excel · SpreadsheetBench (agent)", "sbv_agentic": "Excel · SpreadsheetBench-Verified (agent)",
    "sb_agentic_think": "Excel · SpreadsheetBench (agent, thinking)",
    "sbv_agentic_think": "Excel · SpreadsheetBench-Verified (agent, thinking)",
    "srl_single": "Excel · SpreadsheetBench-Verified 120 (single-shot, v1 protocol)",
    "excel": "Excel · formulas (synthetic v2)", "excel_code": "Excel · openpyxl code",
}


def ci95(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    p = sum(xs) / n
    var = sum((x - p) ** 2 for x in xs) / max(1, n - 1)
    return 1.96 * math.sqrt(var / n)


def paired_boot(a, b, iters=2000, seed=0):
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="base,v1,v2")
    a = ap.parse_args()
    labels = a.labels.split(",")
    reps = {l: json.load(gzip.open(os.path.join(OUT_DIR, f"{l}.json.gz"))) for l in labels}
    summary = {"labels": labels, "meta": {l: reps[l].get("meta") for l in labels}, "suites": {}}
    lines = ["| Suite | n | " + " | ".join(labels) + " | " + " | ".join(f"Δ {l} vs {labels[0]}" for l in labels[1:]) + " |",
             "|---|---:|" + "---:|" * (2 * len(labels) - 1)]
    for suite, name in NAMES.items():
        have = [l for l in labels if suite in reps[l]["suites"]]
        if labels[0] not in have or len(have) < 2:
            continue
        S = {l: reps[l]["suites"][suite] for l in have}
        shas = {S[l].get("set_sha") for l in have}
        ns = {S[l]["n"] for l in have}
        if len(shas) > 1 or len(ns) > 1:
            print(f"SKIP {suite}: item sets differ {shas} {ns}")
            continue
        oks = {l: [float(it["ok"]) for it in S[l]["items"]] for l in have}
        row = {l: {"acc": S[l]["acc"], "ci95": ci95(oks[l])} for l in have}
        for l in have:
            for k in ("truncation_rate", "strict_boxed_rate", "strict_rate", "cell_acc", "k", "thinking"):
                if k in S[l]:
                    row[l][k] = S[l][k]
        deltas = {}
        for l in have[1:]:
            lo, hi = paired_boot(oks[labels[0]], oks[l])
            deltas[l] = {"delta": S[l]["acc"] - S[labels[0]]["acc"], "ci95": [lo, hi]}
        summary["suites"][suite] = {"name": name, "n": S[labels[0]]["n"], "by_label": row, "delta_vs_first": deltas}
        cells = [f"{100 * row[l]['acc']:.1f}% ±{100 * row[l]['ci95']:.1f}" if l in row else "—" for l in labels]
        dcells = [f"{100 * deltas[l]['delta']:+.1f} [{100 * deltas[l]['ci95'][0]:+.1f}, {100 * deltas[l]['ci95'][1]:+.1f}]"
                  if l in deltas else "—" for l in labels[1:]]
        lines.append(f"| {name} | {S[labels[0]]['n']} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
        if suite in ("excel", "excel_code"):  # per split breakdown
            for split in ("in_dist", "held_out"):
                vals = {}
                for l in have:
                    xs = [float(it["ok"]) for it in S[l]["items"] if it.get("split") == split]
                    vals[l] = sum(xs) / max(1, len(xs))
                if any(vals.values()):
                    summary["suites"][suite].setdefault("splits", {})[split] = vals
                    lines.append(f"| &nbsp;&nbsp;↳ {split} | | " + " | ".join(f"{100 * vals[l]:.1f}%" if l in vals else "—" for l in labels)
                                 + " |" + " |" * (len(labels) - 1))
    md = "\n".join(lines)
    print(md)
    json.dump(summary, open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=1, default=str)
    open(os.path.join(OUT_DIR, "summary.md"), "w").write(md + "\n")
    print("wrote", os.path.join(OUT_DIR, "summary.json"))


if __name__ == "__main__":
    main()
