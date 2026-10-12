# v2 plan — fix v1 setbacks and top every benchmark we track

## Context
v1 (LoRA r=64 on Gemma-4-E4B-it, 8.6k rows) improved Excel but damaged math (see `README.md`, `benchmarks/results.csv`):

| Metric | Base | v1 | Best published (target to beat) |
|---|---:|---:|---|
| GSM8K | 92.4 | 78.0 | 94.4 Gemma 3 12B IT |
| MATH-500 | 60.0 (thinking off) | 48.7 | **97.4 Qwen3-8B thinking** |
| SpreadsheetBench Pass@1 | 17.5 (single-shot, Verified-120) | 25.0 | 23.4 Spreadsheet-RL 4B / 23.3 o3 (agentic, full set) |
| Excel synthetic held-out | 68.8 | 75.0 (PMT 100→0) | n/a (ours) |
| openpyxl code | 66.7 | 100 | n/a (ours) |

Root causes found in the per-item outputs (`bench/base.json`, `bench/ft.json` on Drive):
1. **Style collapse.** Terse GSM8K/MathInstruct references (`<<…>>`, `####`, "The answer is X") replaced Gemma's long chain-of-thought and `\boxed{}`. v1 responses are about 6× shorter.
2. **Thinking was off everywhere.** Qwen3's 97.4 is a thinking-mode score; we never measured Gemma-4's thinking mode.
3. **Template overfitting and forgetting.** 12 formula templates gave 100% in-distribution, but `PMT` broke (argument order scrambled).
4. **Protocol mismatch on SpreadsheetBench.** Published scores come from a tool-using agent on the full benchmark; ours is a single-shot formula.

Decisions (from user): thinking **on for math only** (router), **~100 CU**, math data from **open reasoning datasets + self-distillation + Muse 1.3 Spark Free** (opencode API, user supplies), and **build an agentic harness** for an apples-to-apples SpreadsheetBench comparison.

## Targets and stop rule
- **GSM8K (full 1,319, thinking):** ≥ 95.0
- **MATH-500 (full 500, thinking, pass@1):** ≥ 97.5. Stretch: a 4B-effective model reaching Qwen3-8B-thinking territory is uncertain. Phase 0 measures the gap before we spend.
- **SpreadsheetBench (full split, agentic, Pass@1):** > 23.4. Note the closed agents in Spreadsheet-RL's Table 1 are not in our chart: ChatGPT agent 45.5, Copilot Agent Mode 57.7.
- **Our suites:** held-out formula families ≥ base in every family (PMT restored); openpyxl stays at 100.
- **No regressions:** every metric ≥ base. Report pass@1 only; majority voting is never mixed into the headline.
- **Stop rule:** if Phase 0 shows E4B thinking on MATH-500 below 90, flag that 97.5 is likely out of reach. Pursue the other targets and report the honest ceiling instead of overspending.

## Phase −1 — Benchmark harness audit and fixes (do first; CPU runtime + local unit tests)
`colab/05_benchmark.py` was audited line by line (2026-10-11, read-only). Wiring is correct end to end: the same items, prompts and scorers are used for base and v1, and the gold self-checks pass. But the issues below make some numbers wrong or not comparable. **v1's math scores are lower bounds** (findings 1–4), so re-measure base before treating any gap as real.

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | MATH-500 equivalence uses `norm_tex` string matching. It misses `\frac12`≡`\frac{1}{2}`≡`0.5`, `x=3`≡`3`, `\sqrt2`, intervals and unordered sets | Under-counts correct answers for both models; not comparable to published | Use HF `math-verify` (the parser and verifier Qwen and OpenR1 use); keep `norm_tex` only as a logged secondary |
| 2 | Math prompts carry the spreadsheet `SYSTEM` prompt, and MATH uses a non-standard instruction | Distorts math behaviour; differs from published protocol | Math suites: no system prompt (or a neutral one), and the standard "Please reason step by step, and put your final answer within \boxed{}." |
| 3 | `max_new_tokens` 1024 (MATH) / 768 (GSM8K) with no truncation tracking | Cut-off answers count as wrong without anyone noticing | Record `finish_reason` / hit-limit per item and report the truncation rate; 8k tokens in thinking mode |
| 4 | Decoding uses `skip_special_tokens=True` | With thinking on, the thought text merges into the answer and numbers inside thoughts get extracted | Decode with special tokens, split on `<channel|>`, and score only the final channel; store thoughts separately |
| 5 | `record()` saves outputs cut to 1,500 chars | Post-hoc rescoring is impossible (this blocked the v1 MATH rescore) | Save full outputs, plus prompts and gold |
| 6 | `recalc()` ignores the LibreOffice exit code, and a `TimeoutExpired` exception crashes the whole run | A failed recalculation is silently scored as a wrong answer, or the run dies | Check each output file exists, retry each file alone, and report `harness_error` separately from `wrong` |
| 7 | `score_srl` swallows `apply_srl` exceptions after the input was already copied | The unmodified workbook gets scored | Track an apply-failed state explicitly, and score it as `harness_error` (model formula invalid) with a reason |
| 8 | No **no-op control**: tasks whose *input* workbook already matches gold (common in "fix the formula" debugging tasks) pass with no edit | Inflates SpreadsheetBench single-shot and agentic scores | `validate_srl` also scores the untouched input; drop or flag tasks that pass as a no-op |
| 9 | The benchmark item sets are regenerated by `--validate-srl` / `excel_tasks.py --split bench` with no pinning (the valid set moved 207→206 between runs) | Base and fine-tuned runs could silently score different items | Write the sets once, store a sha256 of each set in every report, and have `06_compare.py` refuse mismatched hashes or misaligned items |
| 10 | Reports don't record model revision, adapter hash, decoding settings, package versions or LibreOffice version | Results aren't reproducible | Add a `meta` block to each report |
| 11 | `values_equal` accepts numeric *strings* as numbers, and `True == 1` | Text results can pass number checks | Compare types strictly when gold is numeric; strings are trimmed and compared case-sensitively |
| 12 | `excel_code` runs model-written code with access to the mounted Drive | Generated code could modify or delete Drive files | Run as an unprivileged user (`sudo -u nobody`) in a temp dir with no Drive access, keeping the time limit |
| 13 | GSM8K `last_number` falls back to "last number in text" | Can credit a number taken from working steps | Keep the fallback but log which rule fired; report the strict "Final answer / boxed only" rate too |

**Required tests (added before re-running anything):**
- Local unit tests for parsers and equivalence:
  - math-verify cases
  - the formula-parser cases already used in the audit
  - `values_equal` type cases
  - thinking-channel splitting on a rendered Gemma-4 example
- A fixture-workbook test for `apply_srl`, the fill logic and the no-op control.
- **Gold-replay self-check:** gold answers must score 100% on every suite, including GSM8K and MATH (the gold string pushed through the extractor and equivalence).
- **Rescore without the GPU:** re-score v1's saved outputs with the fixed scorers to confirm the scorers alone shift the numbers. Note that v1 outputs were truncated (finding 5), so a clean re-measure of base is still needed in Phase 0.

## Dataset catalog (discovered via Monid MCP + verified on the Hugging Face API, 2026-10-11)
**How it was gathered:**
- About 30 searches through Monid: TinyFish web and paper search (free), Search1API ($0.001 each), and Google Dataset Search ($0.002). Total spend was about $0.01 of the $2.12 balance.
- Every hit was then checked against the Hugging Face API (free): license, gating, downloads and a first-rows schema sample.
- The remaining ~$2.10 is kept for paper full-text and README fetches during execution (for example, confirming FormulaSPIN and Sheetpedia data access).

**The gate every dataset passes before training:**
- License recorded in `data/dataset_manifest.json` with a `commercial_ok` flag.
- A verifiable answer field, or an execution check.
- `data/decontam.py`: 13-gram overlap plus workbook-hash checks against GSM8K test, all of MATH test, every SpreadsheetBench, v1, v2 and Verified instruction and workbook, and our benchmark seeds.
- A length cap on traces (≤ 4k tokens).
- NC/SA/unknown-license rows go in a separate pool that is off by default, so the run stays clean for a later commercial ablation.

### A. Math (thinking-format SFT and rejection-sampling problem pools)
| Dataset | License | Use | Notes |
|---|---|---|---|
| `zwhe99/DeepMath-103K` | MIT | **Primary SFT**: three R1 solutions per problem plus `final_answer` and `difficulty` | Keep difficulty ≥ 4, take the shortest *verified* trace; good MATH-500 coverage |
| `open-r1/OpenR1-Math-220k` (default) | Apache-2.0 | SFT | Keep `correctness_math_verify == True`, `finish_reasons == stop`, shortest correct generation |
| `nvidia/OpenMathReasoning` (`cot` split) | CC-BY-4.0 | SFT, harder tail | Uses `pass_rate_72b_tir` to pick mid-difficulty problems; drop TIR/code-mode |
| `nvidia/AceReason-1.1-SFT` | CC-BY-4.0 | SFT (math subset) | Long traces; cap length |
| `open-thoughts/OpenThoughts3-1.2M` | Apache-2.0 | SFT (math subset), diversity | Sample only |
| `agentica-org/DeepScaleR-Preview-Dataset` | MIT | Problem pool (40k, answers) for **self-distillation and Muse** | No traces needed |
| `AI-MO/NuminaMath-1.5`, `AI-MO/NuminaMath-CoT` | Apache-2.0 | Problem pool, short CoT kept only as a fallback | Short CoT caused v1's collapse, so problems only |
| `SynthLabsAI/Big-Math-RL-Verified` | Apache-2.0 (gated: auto) | Problem pool with verified answers | Accept terms once |
| GSM8K train, `EleutherAI/hendrycks_math` train | MIT | Self-distillation problem pool | Already in manifest |
| `nvidia/Nemotron-Post-Training-Dataset-v1` math | CC-BY-4.0 | Optional extra traces | Very large; sample |
| *Off by default:* `a-m-team/AM-DeepSeek-R1-Distilled-1.4M` | **CC-BY-NC-4.0** | — | NC; research ablation only |

### B. Excel formulas, workbooks and agentic spreadsheet work
| Dataset | License | Use | Notes |
|---|---|---|---|
| `Spreadsheet-RL/Spreadsheet-RL` (ExcelForum train) | CC-BY-SA-4.0 | Real formula SFT (3,777 rows, existing `build_srl.py`) **and** agentic trajectory tasks | Posts dated after 2024-01-01 per the paper, so separate from SpreadsheetBench |
| `xTronz/nl2formula` (NL2Formula, 70.8k pairs over 21.7k tables) | Apache-2.0 | **NL→formula SFT**: table grid plus question, answer is a formula | Many use `FILTER`/dynamic arrays, so the LibreOffice upgrade below is needed to verify; sample about 5k, balanced across functions and levels |
| `tianzl66/Sheetpedia_xlsx` / `Sheetpedia_json*` (~290k real spreadsheets) | CC-BY-SA-4.0 | **Formula mining**: extract real formula cells with their referenced context, generate the instruction (self or Muse "reverse instruction"), verify by recalculation | Includes forum spreadsheets, so dedupe workbooks against SpreadsheetBench by hash and content |
| `JetBrains-Research/excelforum-nemo-gym` | **none stated** | openpyxl-program tasks with verifier metadata (code-route agent data) | Task IDs look identical to Spreadsheet-RL (`task-job-…`), so dedupe by ID; license unknown, off by default until clarified |
| `piergiuliol/financial-excel-modeling-sft` | **none stated** | Financial-model openpyxl SFT (messages) | High relevance to the PMT/NPV gap; off by default until the license is confirmed |
| `sequelbox/Tachibana` | Apache-2.0 | Python/openpyxl/pandas code SFT (filter to spreadsheet tasks) | Sample |
| `Salesforce/xlam-function-calling-60k` (gated: auto), `NousResearch/hermes-function-calling-v1`, `glaiveai/glaive-function-calling-v2` | CC-BY-4.0 / Apache-2.0 | About 1k rows of generic tool-calling to make Gemma-4's native tool format robust | Convert to Gemma `tool_calls` format |
| `TableQAKit/Reasoning-Table` | Apache-2.0 | Table-reasoning traces (SQL-style); optional | Low priority |

### C. Financial and table numerical reasoning (closes the PMT/NPV gap; turned into spreadsheet tasks)
| Dataset | License | Use |
|---|---|---|
| `ibm-research/finqa` | CC-BY-4.0 | Table plus question → convert to a grid prompt; answer as formula plus value; verify numerically |
| `next-tat/TAT-QA` | CC-BY-4.0 | Same conversion (hybrid table and text) |
| `bevaya/MultiHiertt` | MIT | Multi-table numeric reasoning |
| `TheFinAI/Fino1_Reasoning_Path_FinQA(_v2)` | CC-BY-4.0 (gated: auto) | Reasoning paths for FinQA; generated by GPT-4o, so check that provider's terms before training, otherwise problems only |
| *Off by default:* `TheFinAI/FinCoT` (CC-BY-NC-SA), `cerebras/TAT-QA-Arithmetic-CoT` (CC-BY-NC) | NC | Research ablation only |

### D. Extra evaluation only (never trained on) — broaden "best in category" claims
- `KAKA22/SpreadsheetBench`: CC-BY-SA, v1 and Verified.
- `KAKA22/SpreadsheetBench-v2`: MIT, 297 non-visual tasks via the Spreadsheet-RL archive.
- `surgeai/GDP.xlsx`: Apache-2.0, a domain-judgement spreadsheet QA benchmark.
- `FinWorkBench/Finch`: CC-BY-3.0, finance workbook workflows.
- `SheetForge/OfficeBench_excel_part`: Apache-2.0.
- `yale-nlp/FinanceMath`: MIT, gated — finance math reasoning, which directly tests the PMT-style gap.
- `Longitude-Labs/bluefin-release`: CC-BY-NC, eval only.

These are added to `05_benchmark.py` only after Phase −1's harness fixes. They aren't counted toward the "beat the published numbers" goal unless published comparison points exist for them.

### Harness and tooling consequences
- **Upgrade LibreOffice to ≥ 24.8** in Colab (official .deb tarball or AppImage, not the apt 24.2). This adds `XLOOKUP`, `FILTER`, `SORT`, `UNIQUE` and `LET` support, so NL2Formula and modern-Excel answers can be verified by recalculation instead of being dropped. Re-run every gold self-check after the upgrade.
- **New loaders**, one per source, writing the Gemma chat format with optional `reasoning_content` and `tool_calls`:
  - `data/math_open.py`
  - `data/nl2formula.py`
  - `data/sheetpedia_mine.py`
  - `data/finqa_to_sheet.py`
  - `data/toolcall_mix.py`
- **Mix cap stays at about 15–20k rows** to fit the training CU. The extra sources widen the choice of rows; they don't grow the run. Each source gets a quota, and the selection is logged in the manifest.

**Training-recipe evidence surfaced by the search** (read before Phase 3):
- "Selecting Diverse SFT Traces Improves Post-RL Generalization" (arXiv 2609.33780): pick diverse traces, not the most similar ones.
- "Mapping post-training forgetting in language models at scale" (ICLR 2026): forgetting patterns, and model merging does not reliably fix them. Supports the replay data plus dev-set checkpoint selection.
- "THRIFTY: Cost-Constrained Reasoning-Data Synthesis for Small Language Models" (COLM 2026 workshop): budgeted trace synthesis for small models.
- "FormulaSPIN" (ACL 2026): self-play for natural-language→formula. Optional Phase 3b once SFT plateaus.

## Phase 0 — Measure the real gap (about 8 CU)
- Benchmark harness upgrades in `colab/05_benchmark.py`:
  - `--thinking` passes `enable_thinking=True` to `apply_chat_template` and raises the math token budget to 8k (thinking) or 1k (off).
  - `--full` evaluates all of GSM8K test and MATH-500 instead of samples.
  - `--backend vllm`: vLLM 5–10× faster generation with LoRA support, installed in a separate `uv` venv so Colab's torch isn't touched. Falls back to the current HF batched `generate()`.
  - Keep the existing scorers: `last_number`, `last_boxed`/`norm_tex`. Promote the format-fair MATH extractor (boxed or "answer is") from the notebook into the module.
- Run **base, thinking on**, on full GSM8K and MATH-500. This becomes the real baseline for "thinking for math".
- Run v1 the same way so the cost of the thinking flag is visible for both.
- **CU saving:** do all CPU work (data building, decontamination, harness debugging, LibreOffice) on a CPU runtime. Attach the A100 only for generation and training.

## Phase 1 — Agentic SpreadsheetBench harness (CPU runtime, under 2 CU)
- New `agent/spreadsheet_tools.py` with tools shared by benchmark, training-data generation and `offline-app/`:
  - `list_sheets`, `read_range(sheet, range, mode=cells|summary)`, `find_cells`
  - `write_formula(sheet, cell, formula)`, `fill(sheet, src, dest_range)`, `write_values`
  - `recalc_and_read(sheet, range)`
  - Reuse `recalc`, `xlfn`, `locale_commas`, `values_equal`, `apply_srl` and the `Translator` fill logic from `colab/05_benchmark.py`.
- Use Gemma-4's native tool calling, which its chat template supports (`tool_calls` → `<|tool_call>call:…`). Cap at 12 turns.
- New suite `spreadsheetbench_agentic` in `05_benchmark.py`:
  - The full SpreadsheetBench test split from the Spreadsheet-RL archive (`spreadsheetbench/`, ~2.7k cases), with a smaller Verified-400 view.
  - Scoring follows the paper: every cell in the answer range matches after recalculation.
  - Run the same gold-reproduction filter as `validate_srl` and report how many tasks LibreOffice 24.2 can grade. If it can't grade some tasks, report on the gradable subset and say so.
- Keep the v1 single-shot suites (`excel`, `excel_code`, `srl`) for continuity.

## Phase 2 — v2 training data (generation mostly off-GPU)
Every source passes **decontamination**: a new `data/decontam.py` drops 13-gram overlaps with GSM8K test, all of MATH test (not only MATH-500), and every SpreadsheetBench instruction.

**Math (thinking-format rows: `reasoning_content` = trace, `content` = short answer ending in `\boxed{}`)**
- New `data/math_open.py` pulls the open reasoning datasets (sources and filters in the catalog, section A) and keeps verified-correct, shorter traces (≤ 3k tokens, to fit the training budget and app latency):
  - `nvidia/OpenMathReasoning` (CC-BY-4.0)
  - `open-r1/OpenR1-Math-220k` (Apache-2.0)
  - `AI-MO/NuminaMath-CoT` (Apache-2.0)
  - Target about 4k rows weighted toward MATH-like levels 3–5, and 1k GSM8K-style rows.
- New `data/self_distill.py` runs E4B with thinking on (vLLM, sampled at temp 1.0, top_p 0.95, top_k 64, k=4) over GSM8K train and MATH train. It keeps the shortest correct trace per problem: rejection sampling, the same answer checkers as the benchmark. This preserves Gemma's own style; target about 3k rows.
- New `data/teacher_distill.py` runs **locally on the Mac** (0 CU) and calls Muse 1.3 Spark Free through the user's opencode API. The key comes from an env var, never committed.
  - **First, confirm Muse's terms allow using its outputs for training.** If they don't, drop this source.
  - Use it only on problems self-distillation failed (the hard tail), with the same verification. Target 1–2k rows.
- **Hold-outs:** 300 problems from MATH test outside MATH-500 and 300 from GSM8K train form a math **dev set** for checkpoint selection. The test benchmarks are never used to choose anything.

**Excel**
- **Real-world:** keep `data/build_srl.py` (3,777 ExcelForum formula tasks). Hold out 150 tasks as an Excel dev set.
- **Agentic trajectories:** generate them on Spreadsheet-RL ExcelForum train tasks with the Phase 1 tools, through two routes:
  - (a) Muse as teacher, run locally. This needs LibreOffice on the Mac (`brew install --cask libreoffice`, with the user's approval).
  - (b) E4B self-play on Colab.
  - Keep only trajectories whose final workbook matches `target.xlsx` (outcome-verified rejection sampling). Target 2–3k.
- **Synthetic** (`data/excel_tasks.py` v2):
  - Grow from 16 to about 40 formula families, adding financial (`PMT/FV/PV/NPV/IRR/RATE/NPER/XNPV`), date (`EOMONTH/NETWORKDAYS/DATEDIF`), text (`TEXTJOIN/MID/SUBSTITUTE/TRIM`), lookups (two-way INDEX/MATCH, approximate match), conditional aggregates and array (`SUMPRODUCT` multi-criteria).
  - 4–6 prompt paraphrases per family, randomized sheet names and headers, tables not anchored at A1, distractor columns.
  - A fresh held-out set (e.g. `XNPV`, `NETWORKDAYS`, two-way lookup, `TEXTJOIN`) while `PMT` moves into training. Keep the rotation documented so held-out remains honest.
  - Shrink to about 1.2k rows (v1: 1.6k from 12 templates).
- **Replay against forgetting:** 1.5k rows of the base model's own answers to diverse general and Excel-knowledge prompts (self-generated, so they carry no style drift).

**v2 mix:** about 15k rows; math ~55% (thinking), Excel ~45% (agentic 2.5k, real formulas 3k, synthetic 1.2k, replay 1.5k). The system prompt for math rows sets thinking on and Excel rows set it off, which teaches the router behaviour.

## Phase 3 — Training (about 40 CU)
- Changes in `colab/02_train_lora_r64_keep_image.py`:
  - **Fix the loss mask for thinking rows.** `build_features` currently splits at `full.rfind(answer)`, which would mask the thought channel as prompt. Instead split at the rendered generation prompt (`render(msgs[:-1], add_generation_prompt=True)`) and assert `full.startswith(prompt)`. Keep the existing mismatch counter as a hard failure.
  - Render with `enable_thinking` per row, and pass `reasoning_content` and tool-call messages through.
  - Raise `--seq` to 4096 and sort-group by length, keeping the existing VRAM probe. Try `liger-kernel` fused linear cross-entropy to avoid materializing the 262k-vocab logits, which caused batch 4's out-of-memory error. If Gemma-4 support is missing, fall back to batch 1 with accumulation 16.
  - **Hyperparameters:** LoRA r=64/α=64 kept, LR 1e-4 (was 1.5e-4), 2 epochs over math traces only if the dev set is still rising. Save every 200 steps.
- New `colab/07_select_ckpt.py` scores each checkpoint on the dev sets (math dev with thinking, Excel dev, synthetic dev seed, PMT probe) and picks the best by worst-case regression against base.
- Budget: about 3h A100 for the main run, plus a reserved ~1h for one corrective iteration (for example, re-weighting the mix if math or Excel lags on dev).

## Phase 4 — Final benchmark and report (about 25 CU)
- One run each for base (thinking on and off) and v2 on the full suites: GSM8K, MATH-500, agentic SpreadsheetBench (full + Verified-400), and the v1 single-shot suites.
- Update `benchmarks/make_report.py`: add v2 and base-thinking rows, add protocol-matched published rows, and keep "ours" and "published" visually separate. Regenerate the CSVs, the PNG and the README section.
- Update `offline-app/`:
  - A thinking router that turns thinking on for math and multi-step requests.
  - The `agent/spreadsheet_tools.py` schema in `tool_schema.json`.
  - A re-export note for `04_export_gguf.py`.

## CU budget (~100)
| Phase | A100 hours | CU |
|---|---:|---:|
| 0 thinking baselines (vLLM) | 0.7 | 8 |
| 1 harness (CPU runtime) | — | <2 |
| 2 self-distill + agentic self-play (vLLM) | 1.7 | 20 |
| 3 training + one corrective iteration | 3.5 | 42 |
| 4 final benchmarks | 2.0 | 24 |
| Reserve | — | ~5 |
Teacher distillation and dataset filtering run on the Mac or a CPU runtime at about 0 CU. The A100 is detached between phases.

## Files
- **Modify:** `colab/05_benchmark.py` (thinking, full, vLLM, agentic suite), `colab/02_train_lora_r64_keep_image.py` (mask fix, per-row thinking, liger/seq), `colab/01_dataset.py` (v2 mix), `data/excel_tasks.py` (families, paraphrase, held-out rotation), `data/build_srl.py` (dev holdout, agentic task export), `benchmarks/make_report.py`, `README.md`, `colab/pilot_cells.md`, `offline-app/*`.
- **New:** `agent/spreadsheet_tools.py`, `data/decontam.py`, `data/math_open.py`, `data/self_distill.py`, `data/teacher_distill.py`, `colab/07_select_ckpt.py`.
- **Transfer:** push large JSONL from the Mac (teacher data) to a **private** HF dataset under the user's account. This needs the user to run `hf auth login` locally once; otherwise cells write to Colab and the md5 checks stay as they are.

## Verification
- **Harness self-checks before any model is scored:**
  - `--validate-srl` must report ALL PASS, extended to the new synthetic families and the agentic gold replay (gold formulas written through the tools reproduce the gold values).
  - Decontamination reports zero overlaps.
  - Feature-building reports zero chat-template mismatches, and the supervised-token share is printed. For thinking rows the trace tokens must be counted as supervised.
- **Unit tests run locally:** answer parsers, `values_equal`, tool functions on a fixture workbook, and the thinking-row mask boundary on a rendered example.
- **Selection discipline:** checkpoints are chosen on dev sets only; test benchmarks run once per model.
- **Success:** every target in "Targets" met with 95% intervals reported. Any miss is reported plainly together with the Phase 0 gap.
