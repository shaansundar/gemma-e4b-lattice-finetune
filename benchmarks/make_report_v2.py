"""
make_report_v2 — base vs v1 vs v2 on the v2 harness (colab/05_benchmark.py + colab/06_compare.py), plus published
models for context. Reads benchmarks/v2_summary.json (copy of bench_v2/summary.json from Drive) and writes
results_v2.csv and benchmark_comparison_v2.png.

Published rows come from benchmarks/published.json (copied from the cited reports, never re-run; different protocols).
Usage: uv run --with matplotlib python benchmarks/make_report_v2.py
       uv run --with matplotlib python benchmarks/make_report_v2.py --summary benchmarks/v21_summary.json --tag v21
"""
import argparse, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
# published rows (copied from the cited reports in make_report.py; exported to published.json)
PUBLISHED = [("published", r["model"], r["benchmark"], r["protocol"], r["score_pct"], r["n"], None, r["citation"])
             for r in json.load(open(os.path.join(HERE, "published.json")))]
LABELS = {"base": "Gemma-4-E4B base", "v1": "Gemma-4-E4B + LoRA v1", "v2": "Gemma-4-E4B + LoRA v2",
          "v2.1": "Gemma-4-E4B + LoRA v2.1"}
# our suite -> published benchmark name used in make_report.ROWS
SUITE_TO_PUB = {"gsm8k_think": "GSM8K", "math500_think": "MATH-500", "sb_agentic": "SpreadsheetBench",
                "sb_agentic_think": "SpreadsheetBench", "sbv_agentic": "SpreadsheetBench",
                "sbv_agentic_think": "SpreadsheetBench"}  # Verified subset vs published full set: context only, labelled

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"base": "#2a78d6", "v1": "#eb6834", "v2": "#1baf7a", "v2.1": "#eda100"}  # fixed categorical order, validated
PUB = "#7d7c77"


def load(path):
    return json.load(open(path))


def write_csv(S, tag):
    with open(os.path.join(HERE, f"results_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "model", "suite", "benchmark", "score_pct", "ci95_pct", "n", "delta_vs_base_pts", "delta_ci95"])
        for suite, d in S["suites"].items():
            for lab, v in d["by_label"].items():
                dl = d["delta_vs_first"].get(lab)
                w.writerow(["ours", LABELS.get(lab, lab), suite, d["name"], round(100 * v["acc"], 2), round(100 * v["ci95"], 2),
                            d["n"], round(100 * dl["delta"], 2) if dl else "",
                            f"[{100 * dl['ci95'][0]:+.1f}, {100 * dl['ci95'][1]:+.1f}]" if dl else ""])
        for r in PUBLISHED:
            w.writerow(["published", r[1], "", r[2], r[4], "", r[5] or "", "", ""])


def bars(ax, title, note, rows):
    """rows: [(name, value, color, ours_bool)] top-to-bottom order."""
    rows = rows[::-1]
    y = range(len(rows))
    ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.62, edgecolor=SURFACE, linewidth=2)
    for i, r in enumerate(rows):
        ax.text(r[1] + 1.2, i, f"{r[1]:.1f}%", va="center", fontsize=8.5, color=INK if r[3] else INK2,
                fontweight="bold" if r[3] else "normal")
    ax.set_yticks(list(y))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    for lbl, r in zip(ax.get_yticklabels(), rows):
        if r[3]:
            lbl.set_fontweight("bold")
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(lambda x, _: f"{int(x)}%")
    ax.tick_params(axis="x", colors=INK2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")


def panel_rows(S, suite, pub_suffix=""):
    d = S["suites"].get(suite)
    ours = [(LABELS[l] + " (ours)", 100 * d["by_label"][l]["acc"], COLORS[l], True) for l in S["labels"]
            if d and l in d["by_label"]]
    pub_name = SUITE_TO_PUB.get(suite)
    pub = sorted([(r[1] + pub_suffix, r[4], PUB, False) for r in PUBLISHED if r[2] == pub_name], key=lambda r: -r[1])
    return ours + pub


def draw(S, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11), facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.62})
    bars(axes[0][0], "Math · GSM8K (thinking on)", "Ours: full test set (1,319), 1 sample. Published: report settings",
         panel_rows(S, "gsm8k_think"))
    bars(axes[0][1], "Math · MATH-500 (thinking on)", "Ours: all 500, pass@1 = mean of 2 samples, math-verify",
         panel_rows(S, "math500_think"))
    sb = next(s for s in ("sb_agentic_think", "sb_agentic", "sbv_agentic_think", "sbv_agentic") if s in S["suites"])
    full = sb.startswith("sb_")
    mode = ", thinking on" if sb.endswith("_think") else ""
    note = (f"Ours: full set{mode}, the 2,182 of 2,722 tasks LibreOffice can grade. Published: their agents — context only"
            if full else f"Ours: Verified subset (358 gradable){mode}. Published: full set, their agents — context only")
    bars(axes[1][0], "Excel · SpreadsheetBench Pass@1 (agent)", note, panel_rows(S, sb, "" if full else " · full set"))
    ax = axes[1][1]
    suites = [s for s in ("excel", "excel_code", "srl_single", "sbv_agentic", "sbv_agentic_think") if s in S["suites"]]
    labels = S["labels"]
    w = 0.8 / len(labels)
    for k, l in enumerate(labels):
        pts = [(i + (k - (len(labels) - 1) / 2) * w, 100 * S["suites"][s]["by_label"][l]["acc"])
               for i, s in enumerate(suites) if l in S["suites"][s]["by_label"]]
        ax.bar([p[0] for p in pts], [p[1] for p in pts], w * 0.95, color=COLORS[l], edgecolor=SURFACE, linewidth=1.5)
        for x, v in pts:
            ax.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.5 if len(labels) <= 3 else 6.3, color=INK,
                    fontweight="bold" if l == labels[-1] else "normal")
    short = {"excel": "Formulas\n(synthetic v2)", "excel_code": "openpyxl\ncode", "srl_single": "Verified-120\nsingle-shot",
             "sbv_agentic": "Verified\nagent", "sbv_agentic_think": "Verified agent\n(thinking)"}
    ax.set_xticks(range(len(suites)))
    ax.set_xticklabels([short[s] for s in suites], fontsize=8.5, color=INK)
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(lambda y, _: f"{int(y)}%")
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(SURFACE)
    ax.set_title("Excel suites (ours): " + " vs ".join(labels), loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, "Execution-verified: formulas recalculated in LibreOffice 26.2, code run sandboxed",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    fig.legend(handles=[Patch(color=COLORS[l], label=LABELS[l] + " (measured)") for l in labels] +
               [Patch(color=PUB, label="Other models (published, not re-run)")],
               loc="upper left", bbox_to_anchor=(0.06, 0.955 if len(labels) <= 3 else 0.972), ncol=4 if len(labels) <= 3 else 3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Gemma-4-E4B math + Excel finetune — {labels[-1]} results", x=0.06, y=0.995, ha="left", fontsize=15,
                 fontweight="bold", color=INK)
    fig.text(0.06, 0.012, "Published numbers use their own prompts, decoding and (SpreadsheetBench) agent harness on the full benchmark; "
             "context, not head-to-head. Sources: Qwen3 (2505.09388), Qwen2.5 (2412.15115), Gemma 3 (2503.19786), Spreadsheet-RL (2605.22642).",
             fontsize=7.5, color=INK2, wrap=True)
    fig.savefig(os.path.join(HERE, f"benchmark_comparison_{tag}.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(HERE, "v2_summary.json"))
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    S = load(a.summary)
    write_csv(S, a.tag)
    draw(S, a.tag)
    print(f"wrote results_{a.tag}.csv, benchmark_comparison_{a.tag}.png")
