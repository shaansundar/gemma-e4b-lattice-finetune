"""Accuracy by suite for every end-user / opencode benchmark run that has finished a suite.

Reads benchmarks/end_user/<label>.json (written by eval_lattice/run_end_user.py). Failed jobs (provider errors and
timeouts) count as wrong, and their number is printed on each bar so a low score can be told apart from a model failing.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = [("cmd", "Workbook commands"), ("qa", "Formulas / data Q&A"), ("excelforum", "ExcelForum tasks"),
          ("docs", "Lattice how-to docs"), ("script", "Scripting")]
# Fixed order = fixed palette slot (validated set, see references/palette.md); never reordered by score.
MODELS = [("e4b-enduser", "E4B (local, llama.cpp)"), ("e2b-enduser", "E2B (local, llama.cpp)"),
          ("oc-muse-spark-1.3-contributor-free", "muse-spark-1.3 (opencode)"),
          ("oc-nemotron-3.5-lightning-free", "nemotron-3.5-lightning (opencode)"),
          ("oc-longcat-2.5-preview-free", "longcat-2.5-preview (opencode)"),
          ("oc-space-bunny-free", "space-bunny (opencode)")]
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"

data = {}
for label, _ in MODELS:
    path = os.path.join(HERE, f"{label}.json")
    if os.path.exists(path):
        data[label] = json.load(open(path))["suites"]

fig, axes = plt.subplots(len(SUITES), 1, figsize=(9, 2.1 * len(SUITES) + 1.4), facecolor=SURFACE)
for ax, (suite, title) in zip(axes, SUITES):
    ax.set_facecolor(SURFACE)
    rows = []
    for (label, name), slot in zip(MODELS, SLOTS):
        s = data.get(label, {}).get(suite)
        if s is None:
            continue
        items = s["items"]
        failed = sum(i["end"] in ("provider_error", "timeout") for i in items)
        rows.append((name, s["acc"] * 100, len(items), failed, slot))
    if not rows:
        ax.text(0.5, 0.5, "no finished runs yet", transform=ax.transAxes, ha="center", va="center", color=INK2)
    for y, (name, acc, n, failed, slot) in enumerate(rows):
        ax.barh(y, acc, height=0.62, color=slot)
        note = f"{acc:.0f}%  (n={n}" + (f", {failed} failed)" if failed else ")")
        ax.text(acc + 1.2, y, note, va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=INK2, labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.grid(axis="x", color=INK2, alpha=0.15, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold")

axes[-1].set_xlabel("accuracy, % of tasks (failed provider calls count as wrong)", color=INK2, fontsize=8.5)
fig.suptitle("Lattice assistant benchmark: accuracy by suite (each suite a run finished)", x=0.02, ha="left",
             color=INK, fontsize=12, fontweight="bold")
fig.text(0.02, 0.005, "Local models: full suite through the shipped agent. opencode models: free hosted models through "
         "opencode run with the Lattice MCP tools;\nthe providers stalled often, so their n counts are partial "
         "and several rows are scored with failed tasks counted as wrong.", color=INK2, fontsize=7.5, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
out = os.path.join(HERE, "progress_chart.png")
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
