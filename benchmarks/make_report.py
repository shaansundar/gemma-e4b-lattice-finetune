"""
make_report — writes benchmarks/results.csv, results_breakdown.csv and benchmark_comparison.png.

Ours: Gemma-4-E4B-it base vs LoRA v1, measured with colab/05_benchmark.py (greedy, thinking off,
same system prompt; Colab A100, 2026-10-11). Published: numbers copied from the cited reports —
NOT re-run here, and measured with different protocols (see `protocol`), so they are context, not
a head-to-head.

Usage: uv run --with matplotlib python benchmarks/make_report.py
"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN3 = "Qwen3 Technical Report (arXiv 2505.09388), Tables 17-18"
QWEN25 = "Qwen2.5 Technical Report (arXiv 2412.15115), Tables 8-9"
GEMMA3 = "Gemma 3 Technical Report (arXiv 2503.19786), IT results table"
SRL = "Spreadsheet-RL (arXiv 2605.22642), Table 1"
OURS = "this repo: colab/05_benchmark.py, bench/base.json + bench/ft.json"

# (source, model, benchmark, protocol, score %, n, ci95 %, citation)
ROWS = [
    # ours — base (before finetuning) and v1
    ("ours", "Gemma-4-E4B-it (base)", "GSM8K", "test sample, 0-shot CoT, greedy, thinking off", 92.4, 250, 3.3, OURS),
    ("ours", "Gemma-4-E4B-it + LoRA v1", "GSM8K", "test sample, 0-shot CoT, greedy, thinking off", 78.0, 250, 5.1, OURS),
    ("ours", "Gemma-4-E4B-it (base)", "MATH-500", "150-problem sample, greedy, thinking off, boxed-or-'answer is'", 60.0, 150, 7.8, OURS),
    ("ours", "Gemma-4-E4B-it + LoRA v1", "MATH-500", "150-problem sample, greedy, thinking off, boxed-or-'answer is'", 48.7, 150, 8.0, OURS),
    ("ours", "Gemma-4-E4B-it (base)", "SpreadsheetBench", "Verified, 120 harness-valid tasks, single-shot formula, LibreOffice recalc, all cells", 17.5, 120, 6.8, OURS),
    ("ours", "Gemma-4-E4B-it + LoRA v1", "SpreadsheetBench", "Verified, 120 harness-valid tasks, single-shot formula, LibreOffice recalc, all cells", 25.0, 120, 7.7, OURS),
    ("ours", "Gemma-4-E4B-it (base)", "Excel formulas (synthetic)", "192 generated tasks, LibreOffice recalc value check", 57.3, 192, 7.0, OURS),
    ("ours", "Gemma-4-E4B-it + LoRA v1", "Excel formulas (synthetic)", "192 generated tasks, LibreOffice recalc value check", 93.8, 192, 3.4, OURS),
    ("ours", "Gemma-4-E4B-it (base)", "openpyxl code", "30 generated tasks, exec + recalc + format checks", 66.7, 30, 16.9, OURS),
    ("ours", "Gemma-4-E4B-it + LoRA v1", "openpyxl code", "30 generated tasks, exec + recalc + format checks", 100.0, 30, 0.0, OURS),
    # published — GSM8K (instruction-tuned)
    ("published", "Gemma 3 4B IT", "GSM8K", "0-shot CoT, sampling", 89.2, 1319, None, GEMMA3),
    ("published", "Gemma 3 12B IT", "GSM8K", "0-shot CoT, sampling", 94.4, 1319, None, GEMMA3),
    ("published", "Qwen2.5-3B-Instruct", "GSM8K", "report setting", 86.7, 1319, None, QWEN25),
    ("published", "Qwen2.5-7B-Instruct", "GSM8K", "report setting", 91.6, 1319, None, QWEN25),
    ("published", "Llama-3.1-8B-Instruct", "GSM8K", "as reported by Qwen2.5", 84.5, 1319, None, QWEN25),
    # published — MATH-500
    ("published", "Qwen3-4B (non-thinking)", "MATH-500", "non-thinking mode", 84.8, 500, None, QWEN3),
    ("published", "Qwen3-8B (non-thinking)", "MATH-500", "non-thinking mode", 87.4, 500, None, QWEN3),
    ("published", "Qwen3-4B (thinking)", "MATH-500", "thinking mode", 97.0, 500, None, QWEN3),
    ("published", "Qwen3-8B (thinking)", "MATH-500", "thinking mode", 97.4, 500, None, QWEN3),
    ("published", "Qwen2.5-7B-Instruct", "MATH-500", "as reported by Qwen3", 77.6, 500, None, QWEN3),
    ("published", "Gemma 3 12B IT", "MATH-500", "as reported by Qwen3", 85.6, 500, None, QWEN3),
    ("published", "Llama-3.1-8B-Instruct", "MATH-500", "as reported by Qwen3", 54.8, 500, None, QWEN3),
    # published — SpreadsheetBench (full benchmark, multi-turn agent with tools)
    ("published", "Qwen3-4B-Instruct-2507", "SpreadsheetBench", "full benchmark, agent with tools (Spreadsheet Gym), Pass@1", 9.3, None, None, SRL),
    ("published", "Qwen3-4B", "SpreadsheetBench", "full benchmark, agent with tools (Spreadsheet Gym), Pass@1", 11.0, None, None, SRL),
    ("published", "Qwen3-4B-Thinking-2507", "SpreadsheetBench", "full benchmark, agent with tools (Spreadsheet Gym), Pass@1", 12.0, None, None, SRL),
    ("published", "Qwen3-8B", "SpreadsheetBench", "full benchmark, agent with tools (Spreadsheet Gym), Pass@1", 15.9, None, None, SRL),
    ("published", "Qwen3-32B", "SpreadsheetBench", "full benchmark, agent with tools (Spreadsheet Gym), Pass@1", 17.6, None, None, SRL),
    ("published", "GPT-4o", "SpreadsheetBench", "full benchmark, Windows + Excel (OpenAI-reported)", 18.4, None, None, SRL),
    ("published", "Spreadsheet-RL 4B (Qwen3-4B-Thinking + RL)", "SpreadsheetBench", "full benchmark, agent with tools, Pass@1", 23.4, None, None, SRL),
    ("published", "OpenAI o3", "SpreadsheetBench", "full benchmark, OSX + LibreOffice (OpenAI-reported)", 23.3, None, None, SRL),
]

# per-family breakdown of our own suites (base vs v1), from colab/06_compare.py
BREAKDOWN = [
    ("Excel formulas (synthetic)", "in_dist (12 trained families)", 144, 53.5, 100.0),
    ("Excel formulas (synthetic)", "held_out (4 unseen families)", 48, 68.8, 75.0),
    ("Excel formulas (synthetic)", "averageifs", 12, 8.3, 100.0),
    ("Excel formulas (synthetic)", "countifs", 12, 58.3, 100.0),
    ("Excel formulas (synthetic)", "if_tier", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "iferror", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "index_match", 12, 0.0, 100.0),
    ("Excel formulas (synthetic)", "maxifs", 12, 0.0, 100.0),
    ("Excel formulas (synthetic)", "pct_change", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "round_avg", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "sumifs1", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "sumifs2", 12, 58.3, 100.0),
    ("Excel formulas (synthetic)", "vlookup", 12, 0.0, 100.0),
    ("Excel formulas (synthetic)", "wavg", 12, 16.7, 100.0),
    ("Excel formulas (synthetic)", "first_name (held out)", 12, 100.0, 100.0),
    ("Excel formulas (synthetic)", "large_k (held out)", 12, 0.0, 100.0),
    ("Excel formulas (synthetic)", "month_sum (held out)", 12, 75.0, 100.0),
    ("Excel formulas (synthetic)", "pmt (held out)", 12, 100.0, 0.0),
    ("openpyxl code", "in_dist", 18, 44.4, 100.0),
    ("openpyxl code", "held_out", 12, 100.0, 100.0),
    ("openpyxl code", "formatting", 6, 0.0, 100.0),
    ("openpyxl code", "revenue_col", 6, 33.3, 100.0),
    ("openpyxl code", "total_row", 6, 100.0, 100.0),
    ("openpyxl code", "bar_chart (held out)", 6, 100.0, 100.0),
    ("openpyxl code", "validation (held out)", 6, 100.0, 100.0),
    ("SpreadsheetBench", "cell-level accuracy", 120, 24.0, 38.6),
    ("MATH-500", "strict \\boxed{} only", 150, 60.0, 16.0),
]


def write_csvs():
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "model", "benchmark", "protocol", "score_pct", "n", "ci95_pct", "citation"])
        w.writerows(ROWS)
    with open(os.path.join(HERE, "results_breakdown.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "slice", "n", "base_pct", "v1_pct", "delta_pts"])
        for suite, sl, n, b, v in BREAKDOWN:
            w.writerow([suite, sl, n, b, v, round(v - b, 1)])


# palette: reference instance slots 1-2 (validated); published = recessive neutral, every bar value-labelled
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BASE, V1, PUB = "#2a78d6", "#eb6834", "#7d7c77"


def color_for(model):
    if model.startswith("Gemma-4-E4B-it +"):
        return V1
    if model.startswith("Gemma-4-E4B-it"):
        return BASE
    return PUB


def panel(ax, benchmark, title, note):
    # published group (sorted) at the bottom, our two rows on top: different protocols, so no interleaved ranking
    pub = sorted((r for r in ROWS if r[2] == benchmark and r[0] == "published"), key=lambda r: r[4])
    ours = [r for r in ROWS if r[2] == benchmark and r[0] == "ours"][::-1]
    rows = pub + ours
    names = [r[1].replace("Gemma-4-E4B-it (base)", "Gemma-4-E4B (ours, base)")
             .replace("Gemma-4-E4B-it + LoRA v1", "Gemma-4-E4B + LoRA v1 (ours)") for r in rows]
    vals = [r[4] for r in rows]
    cols = [color_for(r[1]) for r in rows]
    y = range(len(rows))
    ax.axhline(len(pub) - 0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(122, len(pub) - 0.38, "ours ↑", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.barh(y, vals, color=cols, height=0.62, edgecolor=SURFACE, linewidth=2, capstyle="round")
    for i, (v, r) in enumerate(zip(vals, rows)):
        ours = r[0] == "ours"
        ax.text(v + 1.2, i, f"{v:.1f}%", va="center", ha="left", fontsize=8.5, color=INK if ours else INK2,
                fontweight="bold" if ours else "normal")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8.5, color=INK)
    for lbl, r in zip(ax.get_yticklabels(), rows):
        if r[0] == "ours":
            lbl.set_fontweight("bold")
    ax.set_xlim(0, 122)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(lambda x, _: f"{int(x)}%")
    ax.tick_params(axis="x", colors=INK2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    ax.set_facecolor(SURFACE)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.42, "wspace": 0.55})
    panel(axes[0][0], "GSM8K", "Math · GSM8K", "Published rows: full test set, report settings")
    panel(axes[0][1], "MATH-500", "Math · MATH-500", "Ours: 150-problem sample, thinking off")
    panel(axes[1][0], "SpreadsheetBench", "Excel · SpreadsheetBench (Pass@1)",
          "Ours: Verified subset, single-shot formula. Published: full set, tool-using agent")
    ours = axes[1][1]
    suites = ["Excel formulas (synthetic)", "openpyxl code", "SpreadsheetBench"]
    labels = ["Excel formulas\n(synthetic, 192)", "openpyxl code\n(30)", "SpreadsheetBench\nVerified (120)"]
    b = [next(r[4] for r in ROWS if r[2] == s and "(base)" in r[1]) for s in suites]
    v = [next(r[4] for r in ROWS if r[2] == s and "LoRA v1" in r[1]) for s in suites]
    x = range(len(suites))
    w = 0.36
    ours.bar([i - w / 2 - 0.01 for i in x], b, w, color=BASE, edgecolor=SURFACE, linewidth=2)
    ours.bar([i + w / 2 + 0.01 for i in x], v, w, color=V1, edgecolor=SURFACE, linewidth=2)
    for i in x:
        ours.text(i - w / 2, b[i] + 1.5, f"{b[i]:.1f}%", ha="center", fontsize=8.5, color=INK)
        ours.text(i + w / 2, v[i] + 1.5, f"{v[i]:.1f}%", ha="center", fontsize=8.5, color=INK, fontweight="bold")
    ours.set_xticks(list(x))
    ours.set_xticklabels(labels, fontsize=8.5, color=INK)
    ours.set_ylim(0, 110)
    ours.set_yticks([0, 25, 50, 75, 100])
    ours.yaxis.set_major_formatter(lambda y, _: f"{int(y)}%")
    ours.tick_params(colors=INK2, labelsize=8, length=0)
    ours.grid(axis="y", color=GRID, linewidth=0.8)
    ours.set_axisbelow(True)
    for s in ours.spines.values():
        s.set_visible(False)
    ours.set_facecolor(SURFACE)
    ours.set_title("Excel suites (ours only): base vs v1", loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ours.text(0, 1.02, "Execution-verified: formulas recalculated in LibreOffice, code executed",
              transform=ours.transAxes, fontsize=7.5, color=INK2, va="bottom")

    fig.legend(handles=[Patch(color=BASE, label="Gemma-4-E4B base (ours, measured)"),
                        Patch(color=V1, label="Gemma-4-E4B + LoRA v1 (ours, measured)"),
                        Patch(color=PUB, label="Other models (published numbers, not re-run)")],
               loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Gemma-4-E4B math + Excel finetune — benchmark results (v1)", x=0.06, y=0.995, ha="left",
                 fontsize=15, fontweight="bold", color=INK)
    fig.text(0.06, 0.015, "Published numbers use different prompts, shot counts, decoding and (for SpreadsheetBench) a tool-using agent "
             "on the full benchmark; treat them as context, not a head-to-head. Sources: Qwen3 (2505.09388), Qwen2.5 (2412.15115), "
             "Gemma 3 (2503.19786), Spreadsheet-RL (2605.22642).", fontsize=7.5, color=INK2, wrap=True)
    fig.savefig(os.path.join(HERE, "benchmark_comparison.png"), dpi=160, facecolor=SURFACE, bbox_inches="tight")


if __name__ == "__main__":
    write_csvs()
    draw()
    print("wrote results.csv, results_breakdown.csv, benchmark_comparison.png")
