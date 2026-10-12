---
name: v2-execution-state
description: "v2 and v2.1 COMPLETE (2026-10-11); results, what failed (SpreadsheetBench target), repo moved to ~/code/Lattice/gemma-e4b-lattice-finetune-"
metadata:
  type: project
---

Repo moved by the user (2026-10-11 ~21:40 IST) to ~/code/Lattice/gemma-e4b-lattice-finetune-. A stray
~/code/gemma-e4b-lattice-finetune-/benchmarks/v21_summary.json was left at the old path (delete was blocked; user told).

v2.1 finished ~15:30 UTC 2026-10-11; README "Benchmark results (v2.1)" + benchmarks/{v21_summary.json,results_v21.csv,
benchmark_comparison_v21.png}; Drive report_v21/, adapter ckpts/v21-r64/checkpoint-30 (dev-selected over 74).
Headline: full SpreadsheetBench (2,182 gradable, thinking agent) base 16.6 = v2.1 16.5 → target 23.4 MISSED
(beats Qwen3-8B 15.9 and Qwen3-4B family; below Qwen3-32B 17.6, GPT-4o 18.4, o3 23.3, Spreadsheet-RL 4B 23.4).
Thinking at inference was the big lever (base SBV 15.6 → 23.2; agent_dev 24.7 → 47.3); SFT on 486 self-play successes added nothing.
v2.1 otherwise best checkpoint: MATH-500 think 93.9 (fixes v2's 91.4), nothink 78.8; synthetic Excel 95.7; openpyxl dropped to 86.1.
Next ideas: RL on hard tasks (Spreadsheet-RL went 12.0 → 23.4 with RL), harder self-play (pass@k on base failures).
Colab-mcp disconnected after the usage-limit pause; Drive results read via Chrome preview.

Related: [[colab-mcp-workflow]], [[gemma-finetune-v1-results]]
