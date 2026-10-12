"""
make_midreport_v2 — progress snapshot of the v2 run (2026-10-11): where the base model stands on the fixed harness,
how much training data is built, which benchmark sets are pinned, and the pipeline status.
Numbers are a snapshot copied from the Colab logs (/content/v2/*.log); regenerate with updated values as phases finish.

Usage: uv run --with matplotlib python benchmarks/make_midreport_v2.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BASE, V1, PUB, DONE, RUN, WAIT = "#2a78d6", "#eb6834", "#7d7c77", "#1baf7a", "#eda100", "#c9c8c2"

# --- snapshot -------------------------------------------------------------------------------------------------
MATH = {  # benchmark -> rows (label, value, color, ours)
    "GSM8K": [("Base · v1 harness (250 sample, thinking off)", 92.4, BASE, True),
              ("v1 · v1 harness", 78.0, V1, True),
              ("Base · v2 harness, thinking off (all 1,319)", 92.19, BASE, True),
              ("Base · v2 harness, thinking on (all 1,319)", 93.25, BASE, True),
              ("Best published: Gemma 3 12B IT", 94.4, PUB, False)],
    "MATH-500": [("Base · v1 harness (150 sample, thinking off)", 60.0, BASE, True),
                 ("v1 · v1 harness", 48.7, V1, True),
                 ("Base · v2 harness, thinking off (all 500)", 75.8, BASE, True),
                 ("Base · v2 harness, thinking on (all 500, 2 samples)", 93.4, BASE, True),
                 ("Best published: Qwen3-8B (thinking)", 97.4, PUB, False)],
}
DATA = [  # (source, rows built or None if pending, quota in the v2 mix)
    ("Self-distilled math (Gemma, verified)", None, 3000), ("Open long-CoT math (OpenR1/OMR)", 1822, 800),
    ("Real-world formulas (ExcelForum)", 3677, 2000), ("Agent oracle trajectories", None, 1500),
    ("Agent self-play (verified)", None, 2000), ("Synthetic Excel v2 (46 families)", 1700, 1200),
    ("NL2Formula (verified)", 2000, 1500), ("FinQA -> sheet formulas (verified)", 1200, 1000),
    ("Tool-calling (xLAM)", 800, 600), ("Replay (base answers)", None, 1000),
]
SETS = [("GSM8K test", 1319, 1319), ("MATH-500", 500, 500), ("Synthetic Excel v2 bench", 336, 336),
        ("SpreadsheetBench-Verified (agent)", 358, 399), ("SpreadsheetBench test (agent)", None, 2722)]
STATUS = [("Harness audit fixes + unit tests", "done"), ("vLLM 0.31 + LibreOffice 26.2 setup", "done"),
          ("Base math benchmarks (full sets)", "done"), ("CPU data builders", "done"),
          ("Self-distillation (2,853 problems x2)", "running"), ("Pin agent benchmark sets", "running"),
          ("Oracle agent trajectories", "running"), ("Base Excel + agent benchmarks", "queued"),
          ("Merge v1 + v1 benchmarks", "queued"), ("Agent self-play", "queued"),
          ("v2 training", "queued"), ("Checkpoint selection (dev only)", "queued"),
          ("v2 benchmarks + final report", "queued")]


def style(ax, title, note):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig = plt.figure(figsize=(15, 12.5), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.9], hspace=0.62, wspace=0.75)

    # math panels
    for k, (bench, rows) in enumerate(MATH.items()):
        ax = fig.add_subplot(gs[0, k])
        rows = rows[::-1]
        y = range(len(rows))
        ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.6, edgecolor=SURFACE, linewidth=2)
        for i, r in enumerate(rows):
            ax.text(r[1] + 1, i, f"{r[1]:.1f}%", va="center", fontsize=8.5, color=INK if r[3] else INK2,
                    fontweight="bold" if "thinking on" in r[0] else "normal")
        ax.set_yticks(list(y))
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.2, color=INK)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(lambda x, _: f"{int(x)}%")
        ax.tick_params(axis="x", colors=INK2, labelsize=8, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style(ax, f"Math · {bench}: base model on the fixed harness",
              "v1 harness under-scored math (string matching, spreadsheet system prompt, truncation)")

    # data built vs quota
    ax = fig.add_subplot(gs[1, :])
    rows = DATA[::-1]
    y = list(range(len(rows)))
    built = [r[1] or 0 for r in rows]
    ax.barh(y, [r[2] for r in rows], color="none", edgecolor=INK2, linewidth=1, height=0.62, linestyle=(0, (3, 2)))
    ax.barh(y, [min(b, r[2]) for b, r in zip(built, rows)], color=[DONE if r[1] else WAIT for r in rows], height=0.62)
    for i, r in enumerate(rows):
        txt = f"{r[1]:,} built · {r[2]:,} in mix" if r[1] else f"in progress · {r[2]:,} planned"
        ax.text(r[2] + 60, i, txt, va="center", fontsize=8.2, color=INK if r[1] else INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.set_xlim(0, 4300)
    ax.tick_params(axis="x", colors=INK2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax, "v2 training data: rows built vs rows used in the mix",
          "Dashed outline = planned rows in the v2 mix; fill = built and verified. All math decontaminated against GSM8K/MATH test")

    # pinned sets
    ax = fig.add_subplot(gs[2, 0])
    rows = SETS[::-1]
    y = list(range(len(rows)))
    ax.barh(y, [100] * len(rows), color=GRID, height=0.55)
    ax.barh(y, [100 * (r[1] or 0) / r[2] for r in rows], color=[DONE if r[1] else WAIT for r in rows], height=0.55)
    for i, r in enumerate(rows):
        ax.text(102, i, f"{r[1]:,} / {r[2]:,} gradable" if r[1] else "filtering…", va="center", fontsize=8.2,
                color=INK if r[1] else INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.set_xlim(0, 150)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    style(ax, "Benchmark item sets (pinned + hashed)", "Agent tasks kept only if LibreOffice reproduces gold and no-op fails")

    # pipeline status
    ax = fig.add_subplot(gs[2, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(STATUS) - 0.5)
    ax.invert_yaxis()
    ax.axis("off")
    col = {"done": DONE, "running": RUN, "queued": WAIT}
    for i, (name, st) in enumerate(STATUS):
        ax.scatter([0.03], [i], s=70, color=col[st], zorder=3)
        ax.text(0.08, i, name, va="center", fontsize=8.5, color=INK if st != "queued" else INK2)
        ax.text(0.98, i, st, va="center", ha="right", fontsize=8, color=INK2)
    ax.set_title("Pipeline status", loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, "Snapshot from Colab logs", transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")

    fig.legend(handles=[Patch(color=BASE, label="Gemma-4-E4B base (measured)"), Patch(color=V1, label="LoRA v1 (measured, v1 harness)"),
                        Patch(color=PUB, label="Published (not re-run)"), Patch(color=DONE, label="done"),
                        Patch(color=RUN, label="running"), Patch(color=WAIT, label="queued / pending")],
               loc="upper left", bbox_to_anchor=(0.06, 0.965), ncol=6, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Gemma-4-E4B v2 — mid-run progress report (2026-10-11)", x=0.06, y=0.995, ha="left", fontsize=15,
                 fontweight="bold", color=INK)
    fig.savefig(os.path.join(HERE, "midreport_v2.png"), dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print("wrote benchmarks/midreport_v2.png")


if __name__ == "__main__":
    main()
