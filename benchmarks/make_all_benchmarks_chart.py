"""One image with every benchmark result in this folder.

Sections (top to bottom):
  1. Our E4B base and fine-tunes (results_v21.csv), with 95% CIs.
  2. Local end-user harness, E4B and E2B (end_user/*.json), the Lattice suites.
  3. Published reference scores (results_v21.csv, source=published). Other protocols and harnesses: context only.

Run from this folder: python3 make_all_benchmarks_chart.py  ->  all_benchmarks.png
"""
import csv, json, os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
# Categorical slots from references/palette.md (validated light set). Each series keeps its slot in every section.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

SUITE_NAMES = OrderedDict([
    ("gsm8k_think", "GSM8K (thinking)"),
    ("gsm8k_nothink", "GSM8K (no thinking)"),
    ("math500_think", "MATH-500 (thinking)"),
    ("math500_nothink", "MATH-500 (no thinking)"),
    ("sbv_agentic", "SpreadsheetBench-Verified (agent)"),
    ("sbv_agentic_think", "SpreadsheetBench-Verified (agent, thinking)"),
    ("sb_agentic_think", "SpreadsheetBench full (agent, thinking)"),
    ("srl_single", "SpreadsheetBench-Verified 120 (single-shot)"),
    ("excel", "Excel formulas (synthetic v2)"),
    ("excel_code", "Excel openpyxl code"),
])
VARIANTS = ["Gemma-4-E4B base", "Gemma-4-E4B + LoRA v1", "Gemma-4-E4B + LoRA v2", "Gemma-4-E4B + LoRA v2.1"]
VARIANT_LABELS = ["E4B base", "LoRA v1", "LoRA v2", "LoRA v2.1"]

with open(os.path.join(HERE, "results_v21.csv")) as f:
    rows = list(csv.DictReader(f))
ours = {}
for r in rows:
    if r["source"] == "ours":
        ours.setdefault(r["suite"], {})[r["model"]] = r
published = [r for r in rows if r["source"] == "published"]

end_user = {}
for label, name in [("e4b-enduser", "E4B"), ("e2b-enduser", "E2B")]:
    with open(os.path.join(HERE, "end_user", f"{label}.json")) as f:
        end_user[name] = json.load(f)["suites"]
END_SUITES = [("cmd", "Workbook commands (288)"), ("qa", "Formulas / data Q&A (96)"), ("excelforum", "ExcelForum tasks (100)"),
              ("docs", "Lattice how-to docs (36)"), ("script", "Scripting (40)")]

fig_height = 0.46 * (len(SUITE_NAMES) + len(END_SUITES) + 3 + len(published) / 2) + 6
fig = plt.figure(figsize=(11, fig_height), facecolor=SURFACE)
pub_gsm = [r for r in published if r["benchmark"] == "GSM8K"]
pub_math = [r for r in published if r["benchmark"] == "MATH-500"]
pub_sb = [r for r in published if r["benchmark"] == "SpreadsheetBench"]
heights = [len(SUITE_NAMES) * len(VARIANTS) * 0.42 + 1.2, len(END_SUITES) * 2 * 0.42 + 1.2,
           len(pub_gsm) * 0.55 + 1.2, len(pub_math) * 0.55 + 1.2, len(pub_sb) * 0.55 + 1.2]
gs = fig.add_gridspec(5, 1, height_ratios=heights, hspace=0.55)


def style(ax, title):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.grid(axis="x", color=INK2, alpha=0.15, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold")


def grouped(ax, labels, series, title, xerr=True):
    """series: list of (name, slot_index, [value or None], [ci or None], [n or None])."""
    n_series = len(series)
    band = 0.8
    for k, (name, slot, vals, cis, ns) in enumerate(series):
        for y, v in enumerate(vals):
            if v is None:
                continue
            pos = y - band / 2 + band * (k + 0.5) / n_series
            h = band / n_series * 0.9
            ax.barh(pos, v, height=h, color=SLOTS[slot])
            ci = cis[y] if xerr else None
            if ci:
                ax.errorbar(v, pos, xerr=ci, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
            note = f"{v:.1f}%" + (f"  (n={ns[y]})" if ns and ns[y] else "")
            ax.text(min(v, 100) + (ci or 0) + 1.2, pos, note, va="center", color=INK, fontsize=7.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, color=INK, fontsize=8.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    style(ax, title)


# 1. Our E4B variants
ax1 = fig.add_subplot(gs[0])
labels, series = [], [(VARIANT_LABELS[k], k, [], [], []) for k in range(len(VARIANTS))]
for suite, suite_label in SUITE_NAMES.items():
    if suite not in ours:
        continue
    labels.append(suite_label)
    for k, variant in enumerate(VARIANTS):
        r = ours[suite].get(variant)
        series[k][2].append(float(r["score_pct"]) if r else None)
        series[k][3].append(float(r["ci95_pct"]) if r and r["ci95_pct"] else None)
        series[k][4].append(int(r["n"]) if r else None)
# Only plot variants that exist for at least one row; a missing bar is simply absent.
series = [s for s in series if any(v is not None for v in s[2])]
grouped(ax1, labels, series, "1. Our E4B base and fine-tunes (results_v21.csv; bars with 95% CI)")
ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLOTS[s[1]]) for s in series],
           labels=[s[0] for s in series], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, labelcolor=INK)

# 2. Local end-user harness
ax2 = fig.add_subplot(gs[1])
labels, series = [name for _, name in END_SUITES], []
for k, model in enumerate(["E4B", "E2B"]):
    vals, ns = [], []
    for suite, _ in END_SUITES:
        s = end_user[model].get(suite)
        vals.append(s["acc"] * 100 if s else None)
        ns.append(len(s["items"]) if s else None)
    series.append((f"{model} (local, end-user harness)", k, vals, [None] * len(vals), ns))
grouped(ax2, labels, series, "2. Local end-user harness: shipped agent, local GGUFs (benchmarks/end_user)", xerr=False)
ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLOTS[s[1]]) for s in series],
           labels=[s[0] for s in series], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, labelcolor=INK)

# 3. Published references, one panel per benchmark, each a single series
for idx, (rows_pub, title) in enumerate([(pub_gsm, "3a. Published: GSM8K"), (pub_math, "3b. Published: MATH-500"),
                                        (pub_sb, "3c. Published: SpreadsheetBench (full set)")]):
    ax = fig.add_subplot(gs[2 + idx])
    labels = [r["model"] for r in rows_pub]
    vals = [float(r["score_pct"]) for r in rows_pub]
    grouped(ax, labels, [("published", 0, vals, [None] * len(vals), [None] * len(vals))], title, xerr=False)

fig.suptitle("All benchmarks in benchmarks/: Lattice assistant and Gemma fine-tunes", x=0.02, ha="left", color=INK,
             fontsize=13, fontweight="bold", y=0.995)
fig.text(0.02, 0.003, "Sections 1 and 2 are ours. Section 3 is other labs' reported numbers under their own protocols, "
         "so compare by order of magnitude only.\nSpreadsheetBench scores are Pass@1 on the full set; ours are on the "
         "2,182 gradable tasks. Local end-user scores count failed tasks as wrong.", color=INK2, fontsize=7.5, ha="left")
fig.subplots_adjust(left=0.27, right=0.74, top=0.955, bottom=0.04)
out = os.path.join(HERE, "all_benchmarks.png")
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(out)
