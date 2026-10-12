---
name: gemma-finetune-v1-results
description: "v1 LoRA (2026-10-11) results — Excel up, math regressed; why, and the planned v2 fix"
metadata:
  node_type: memory
  type: project
  originSessionId: dc561200-7e49-4f26-ac10-8115c6b7552d
  modified: 2026-10-10T20:52:07.025Z
---

v1 adapter `MyDrive/gemma-e4b-lattice/ckpts/full-r64` (8.6k rows, r=64, 1 epoch, 64 min A100). Benchmark (greedy, `colab/05_benchmark.py`, results in `MyDrive/gemma-e4b-lattice/bench/`):
GSM8K 92.4→78.0, MATH-500 60.0→48.7 (format-fair; strict 16.0), Excel synthetic 57.3→93.8 (in-dist 100%, held-out 68.8→75, PMT 100→0 arg order scrambled), openpyxl 66.7→100, SpreadsheetBench-Verified 17.5→25.0 (cell 24→38.6).

**Why:** human-written GSM8K/MathInstruct answers are terse ("<<..>>", "####", "The answer is X") and replaced Gemma's stronger long CoT + \boxed habit; narrow synthetic templates caused forgetting (PMT).
**How to apply:** v2 proposal — self-distilled math (base model CoT, rejection-sampled for correctness), more varied/smaller synthetic share, keep real-world SRL data; re-run the same benchmark. Ask before spending ~25 CU.

Related: [[colab-mcp-workflow]]
