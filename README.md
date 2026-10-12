# gemma-e4b-lattice-finetune

Finetune `google/gemma-4-E4B-it` for mathematics + Excel usage, Colab Pro A100, LoRA r=64 keep-image, offline spreadsheet app.
Since 2026-10-11 it also trains the models behind Lattice's built-in assistant (E4B and E2B tiers).

## Handoff: continuing on the Mac Studio (2026-10-12)

Work moves from the 16 GB MacBook to a Mac Studio (M4 Max, 64 GB). Everything needed is in git, on Google Drive, or
re-downloaded by `scripts/bootstrap_workspace.sh`.

### Where everything lives

| What | Where |
|---|---|
| Lattice app + the assistant crate | [shaansundar/lattice](https://github.com/shaansundar/lattice), branch `feat/in-app-assistant` (public repo; not merged, no PR yet) |
| Training, evals, data generators, Colab scripts | this repo, [shaansundar/gemma-e4b-lattice-finetune](https://github.com/shaansundar/gemma-e4b-lattice-finetune) (private) |
| Generated Lattice training data (96 MB) | `data/lattice/snapshot/lattice-train-out.tar.xz` → unpacked to `~/data/lattice-train/out` |
| Checkpoints, eval reports, GGUF models, chain intermediates | Google Drive `My Drive/gemma-e4b-lattice/`: `ckpts/`, `lattice_eval/`, `bench_v2/`, `gguf/`, `ldata/` |
| Colab notebook (cells driven through colab-mcp) | https://colab.research.google.com/drive/1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM |
| Workspace config (graft skill and hooks, `.mcp.json`) | `workspace/root/` → `~/code/Lattice/` |
| Claude Code memory (decisions, progress, Colab lessons) | `workspace/claude-memory/` → `~/.claude/projects/<key of ~/code/Lattice>/memory/` |
| Plans | `plan/lattice/ASSISTANT_PLAN.md` (assistant), `plan/muse/V2_PLAN.md` (v2) |

### Set up the Mac Studio

1. Install the prerequisites:
   - Xcode command-line tools (`xcode-select --install`) and [Homebrew](https://brew.sh).
   - `brew install gh uv node`, plus Rust via [rustup](https://rustup.rs).
   - Run `gh auth login --git-protocol https` and then `gh auth setup-git`, so git uses HTTPS with gh's token and
     needs no SSH key.
   - Install Claude Code and Chrome with the Claude extension (Claude drives Colab and Drive through it).
2. Clone this repo into the same path as before. The folder name keeps its trailing dash:
   ```sh
   mkdir -p ~/code/Lattice
   git clone https://github.com/shaansundar/gemma-e4b-lattice-finetune.git ~/code/Lattice/gemma-e4b-lattice-finetune-
   ```
3. Run `~/code/Lattice/gemma-e4b-lattice-finetune-/scripts/bootstrap_workspace.sh`, which takes about 20 minutes and is
   safe to re-run. It:
   - clones Lattice on `feat/in-app-assistant`;
   - restores the workspace files and Claude's memory;
   - installs graft and colab-mcp, and registers colab-mcp with Claude Code;
   - unpacks the training data;
   - downloads the Spreadsheet-RL workbooks (about 1 GB) and the llama.cpp b11555 release;
   - builds mistral.rs v0.9.4, `lattice-cli` and the `ask` example.
4. Download `lattice-e4b-Q4_K_M.gguf` (5.3 GB) and `lattice-e2b-Q4_K_M.gguf` (3.4 GB) from Drive
   `My Drive/gemma-e4b-lattice/gguf/` into `~/data/lattice-train/gguf/`.
5. Re-run the script. Its last block should show no `MISSING`. Then copy the handoff prompt, start Claude Code in the
   workspace and paste it:
   ```sh
   pbcopy < ~/code/Lattice/gemma-e4b-lattice-finetune-/workspace/HANDOFF_PROMPT.md
   cd ~/code/Lattice && claude
   ```

Keep the paths `~/code/Lattice` and `~/data/lattice-train`, because scripts, docs and memory use them. A different
macOS user name is fine: the memory folder's name is derived from the workspace path.

Not migrated: your user-level `~/.claude` settings, rules and agents (copy them yourself if you want them), session
transcripts, and the optional Monid dataset-search MCP.

### State at handoff

- **Colab:** the GPU chain finished at 11:04 UTC on 2026-10-12. Nothing is running. Make sure the A100 runtime is
  disconnected (Colab → Runtime → Manage sessions).
- **Models:** E4B was selected at checkpoint 120 and E2B at checkpoint 158, both on dev sets only. Results are in
  [Lattice assistant round](#lattice-assistant-round-2026-10-12) below.
- **Lattice:** the branch is pushed (`a24bbe3`). `cargo xtask ci` passes all 7 steps (621 tests). The model files
  aren't packaged yet.

### What's next

1. **Runtime benchmark (llama.cpp vs mistral.rs): done 2026-10-12, see [Runtime benchmark](#runtime-benchmark-2026-10-12).** This picks the app's runtime. `bench_runtime.py` measures load
   time, memory, time to first token and tokens per second on the real app prompts (rendered by `ask --dump-prompt`).
   Run it for each GGUF, CPU-only with `--threads 4` and on Metal with `--gpu`. The M4 Max is much faster than the
   8 GB laptops the E2B tier targets, so treat its CPU numbers as best cases. Nobody has tested whether mistral.rs
   loads Gemma-4 GGUFs yet.
   ```sh
   R=~/data/lattice-train/runtime
   python3 scripts/bench_runtime.py --gguf ~/data/lattice-train/gguf/lattice-e4b-Q4_K_M.gguf \
     --ask ~/code/Lattice/lattice/target/release/examples/ask \
     --llama-server $R/llama-b11555/llama-b11555/llama-server --mistralrs $R/mistralrs/install/bin/mistralrs \
     --threads 4 --out benchmarks/runtime_e4b_cpu.json        # then --gpu, then the E2B GGUF
   # one real request end to end (agent loop + Lattice tools), with timings:
   ~/code/Lattice/lattice/target/release/examples/ask --server $R/llama-b11555/llama-b11555/llama-server \
     --model ~/data/lattice-train/gguf/lattice-e4b-Q4_K_M.gguf "Make the header row bold and freeze it."
   ```
2. **Package and ship.**
   - Bundle the chosen runtime and both GGUFs in the app's `assistant/` folder (see Lattice `docs/assistant.md`).
   - Decide where the model files are hosted. GitHub release assets max out at 2 GB, so the 5.3 GB E4B file needs
     Hugging Face or a CDN.
   - Add the `ATTRIBUTION.md` rows (the Gemma 4 models, llama.cpp).
   - Open the PR from `feat/in-app-assistant`.
3. **Optional E2B math fix.** E2B's MATH-500 score dropped 6.6 points (see below). Fixing it means another A100
   session of about 1 hour (≈ 12–15 CU) with more math replay or a lower learning rate. To resume on Colab:
   - Run the upload cell with `colab_upload/lattice_round2.txz`, then the launcher cell.
   - The chain (`colab/lattice_chain.sh`) skips every step whose output is already on Drive.
   - To retrain one tier, move its outputs aside with `retire <tier>` from `colab/lattice_lib.sh`.
4. **Next data round, aimed at the weak spots:**
   - ExcelForum tasks (30–35%);
   - command families `tab_color`, `totals_row`, `header_style`, `title_merge`;
   - Q&A families `fix_formula` and `q_growth`.
5. **Housekeeping:** a `mut` warning in `crates/engine/src/cmd/spelling.rs:24` shows up in Lattice's wasm check. It
   predates this branch.

**Colab lessons** (details in memory `colab-mcp-workflow`):
- Keep the launcher cell running: Colab recycles runtimes whose only work is a background job.
- `pgrep -f` matches its own shell, so the pattern needs the `[c]hain` bracket trick.
- vLLM can hang at exit; `evalkit.engine.run_and_exit` works around it.
- Recent runtimes have no LibreOffice.
- Secrets, Drive mounting and file uploads only work through the Colab UI.

## Lattice assistant round (2026-10-12)

Two models fine-tuned for Lattice's built-in assistant. E4B continues from the v2 adapter (learning rate 5e-5, 138
steps). E2B is a fresh LoRA (learning rate 1e-4, 158 steps). Both trained on the Lattice mix plus math and general
replay. Checkpoints were chosen on dev sets only, and every suite below ran once per model. Reports are on Drive
under `lattice_eval/` and `bench_v2/`.

| Suite (n) | E4B: v2 → fine-tuned | E2B: base → fine-tuned |
|---|---|---|
| Workbook commands (288) | 0 → **89.9%**, held-out 62.5% | 0 → **87.2%**, held-out 50.0% |
| Formulas / data Q&A (96) | 2.1 → **85.4%**, held-out 58.3% | 6.3 → **83.3%**, held-out 58.3% |
| Real ExcelForum tasks (100) | 0 → 35% | 0 → 30% |
| Lattice how-to from the docs (36) | 16.7 → 66.7% | 25.0 → 52.8% |
| Scripting (40) | 0 → 85% | 0 → 90% |
| GSM8K, thinking (1,319) | 93.8 → 93.6 (Gemma base 93.3) | 90.9 → 89.7 |
| MATH-500, thinking (500) | 91.4 → 93.2 (Gemma base 93.4) | **89.4 → 82.8** |

- **E4B** gains on every Lattice job with no math regression.
- **E2B** loses 6.6 points on MATH-500, beyond the noise for 500 problems. The 200-problem math dev set used for
  selection didn't show it. Math isn't one of the assistant's four jobs, so this is acceptable for now.
- **The baselines make almost no tool calls**, because they never saw Lattice's tool format. Their zeros measure the
  format as much as the skill.
- **Held-out families are small** (24 and 12 tasks), so those rates have ±10–15-point uncertainty.

## Runtime benchmark (2026-10-12)

Machine: Mac Studio, M4 Max, 64 GB. Runtimes: llama.cpp b11555 (`llama-server`) and mistral.rs v0.9.4 (CPU build). Prompts are
the real first prompts of four assistant requests on the `sales` sample (about 1,540 tokens each), greedy, 128 max tokens,
`--ctx-size 16384`. "Cold" is the first request on a fresh server; "warm" requests share the system-prompt prefix, as in the
app. Raw results: `benchmarks/runtime_{e2b,e4b}_{cpu,gpu}.json` (+ `.log`); end-to-end runs: `benchmarks/ask_runs.log`.

| Tier / mode | Load | RSS loaded (peak) | Cold first token | Warm first token | Generation |
|---|---|---|---|---|---|
| E2B, CPU, 4 threads | 10.2 s (cold file cache) | 4.9 GB (5.1) | 7.5 s | 0.13–0.16 s | 57.6 tok/s |
| E2B, Metal | 1.0 s | 3.6 GB (3.6) | 1.0 s | 0.03–0.17 s | 145–151 tok/s |
| E4B, CPU, 4 threads | 4.1 s | 8.3 GB (8.6) | 14.5 s | 0.22–0.27 s | 33.8 tok/s |
| E4B, Metal | 1.0 s | 5.6 GB (5.7) | 1.4 s | 0.05–0.10 s | 93–96 tok/s |

**mistral.rs doesn't load them.** All four runs fail at startup with:
`Error: GGUF architecture gemma4 is supported only as a multimodal model. Pass its companion projector with --mmproj <file>,
or load from a GGUF repository that publishes one; text-only gemma4 checkpoints are not supported`.
Our GGUFs are text-only and no projector was exported, so mistral.rs v0.9.4 can't run them as they are. I didn't try
`--mmproj` (it needs a file we don't have) or a newer mistral.rs, per "don't spend hours". Its speed is therefore unmeasured.

**End-to-end `ask`** (agent loop + Lattice tools, 4-thread CPU and Metal, one greedy run per request, so a smoke test and not an eval):

| Request | E2B CPU / Metal | E4B CPU / Metal |
|---|---|---|
| Bold + freeze header | correct, 9.0 s / 1.5 s | **failed**: invented tools `format__bold`, `viewproc.freeze` / `view.freezePanes`, then claimed success; 17.0 s / 2.0 s |
| Fastest-growing region | correct (Online, 55.8%), 8.5 s / 0.9 s | **wrong** (`Total`), 16.7 s / 1.7 s |
| Share-of-total column H | correct, filled H4:H17, 10.0 s / 1.5 s | CPU: looped on `#VALUE!` until the 10-step cap (27.6 s, 18k prompt tokens); Metal: header only, 1.7 s |

- On this sample E2B did better than E4B. Three requests prove nothing about the eval numbers above, but the E4B failures
  (invented tool names, a false success message) are worth a look before shipping: tool-name validation or a retry in
  the harness, or a rerun of the E4B checkpoint comparison.
- Cold CPU first token is prefill-bound (about 205 tok/s on E2B, 106 on E4B, for a 1.5k prompt). Real app prompts are 3–5k
  tokens, so an 8 GB laptop will wait much longer than the 7.5 s here. The M4 Max CPU numbers are a best case.
- E2B on CPU needs 4.9 GB resident at `--ctx-size 16384`, which is tight for the 8 GB tier. A smaller context (prompts are
  3–5k tokens) would cut the KV cache. Not tested.

**Recommendation: ship llama.cpp as the sidecar** (what the app already uses). It runs both tiers today; mistral.rs can't load
the GGUFs, and in-process mistral.rs would also need the multimodal path or a re-export. Use Metal/GPU offload when available
(about 2.5× the CPU generation speed and a 5–15× lower cold first token) and keep the CPU path for the E2B tier. Still to
measure: the E2B CPU tier on a real 8 GB machine.

## Benchmark results (v2.1, 2026-10-11)

![v2.1 benchmark comparison](benchmarks/benchmark_comparison_v21.png)

**Goal:** beat every published model on full SpreadsheetBench. The bar was 23.4% (Spreadsheet-RL 4B), with o3 at
23.3%. Closed product agents (ChatGPT agent 45.5%, Copilot Agent Mode 57.7%) were out of scope for a 4B model.

**Result: missed.** With the thinking agent, base and v2.1 both score **16.6%** on the 2,182 gradable full-set tasks.
That beats Qwen3-8B (15.9) and every Qwen3-4B variant (9.3–12.0), but trails Qwen3-32B (17.6), GPT-4o (18.4), o3
(23.3) and Spreadsheet-RL 4B (23.4). The published numbers use their own agent harnesses, so they're context, not
head-to-head.

**What v2.1 changed vs v2**
- **Thinking for spreadsheet agent tasks.** On the agent dev set (93 ExcelForum tasks), base goes from 24.7% with
  thinking off to 47.3% with thinking on, when each turn's thoughts stay in the conversation history. On
  SpreadsheetBench-Verified, base rises from 15.6% to 23.2%. This was the largest gain of the round, and it comes
  from inference settings, not training.
- **Training data (2,674 rows, continued from the v2 adapter at learning rate 5e-5):**
  - 486 verified thinking self-play trajectories (base model, 1,500 held-out ExcelForum tasks, 33% solved).
  - 495 varied oracle trajectories: other-sheet reads, `write_range` / per-cell / fill styles, short or full checks.
  - 124 data-movement trajectories.
  - 509 base-model math traces as replay.
  - 1,060 formula, synthetic Excel, NL2Formula, FinQA, tool-calling and general replay rows.
- **Checkpoint selection on dev sets only.** Step 30 (math 92.5, Excel 94.0, agent 47.3) beat the final step 74
  (92.0 / 93.3 / 40.9). Training longer on the agent data overfit.

| Suite | n | Base | v1 | v2 | v2.1 | Δ v2.1 vs base |
|---|---:|---:|---:|---:|---:|---:|
| **SpreadsheetBench, full set (agent, thinking)** | 2182 | **16.6%** ±1.6 | — | — | 16.5% ±1.6 | −0.0 [−1.3, +1.3] |
| SpreadsheetBench-Verified (agent, thinking) | 358 | **23.2%** ±4.4 | — | — | 20.9% ±4.2 | −2.2 [−6.1, +1.4] |
| SpreadsheetBench-Verified (agent, thinking off) | 358 | 15.6% ±3.8 | 0.8% | 13.1% | **16.5%** ±3.8 | +0.8 [−2.8, +4.5] |
| SpreadsheetBench-Verified 120 (single-shot) | 120 | 16.7% | **25.8%** | 22.5% | 20.0% | +3.3 [−3.3, +10.0] |
| Math · GSM8K (thinking) | 1319 | 93.3% | 74.5% | **93.8%** | 93.7% | +0.5 [−0.5, +1.4] |
| Math · GSM8K (no thinking) | 1319 | 92.2% | 86.3% | **92.3%** | 92.2% | +0.0 [−0.8, +0.8] |
| Math · MATH-500 (thinking, pass@1 of 2) | 500 | 93.4% | 50.8% | 91.4% | **93.9%** | +0.5 [−0.9, +1.8] |
| Math · MATH-500 (no thinking) | 500 | 75.8% | 66.2% | 78.0% | **78.8%** | +3.0 [+0.4, +5.8] |
| Excel · formulas (synthetic v2) | 300 | 41.7% | 79.7% | **95.7%** | **95.7%** | +54.0 [+48.3, +59.7] |
| Excel · openpyxl code | 36 | 75.0% | 94.4% | **100%** | 86.1% | +11.1 [−8.3, +30.6] |

"—" = not run. v1 never calls tools, and v2 was replaced by v2.1, so neither got the thinking-agent runs.
Data: [`benchmarks/results_v21.csv`](benchmarks/results_v21.csv), [`benchmarks/v21_summary.json`](benchmarks/v21_summary.json).
Regenerate with `uv run --with matplotlib python benchmarks/make_report_v2.py --summary benchmarks/v21_summary.json --tag v21`.

**What it says**
- **v2.1 is the best overall checkpoint.** It keeps v2's Excel gains, fixes v2's MATH-500 drop (93.9 vs base 93.4)
  and is significantly better than base on MATH-500 without thinking. openpyxl fell from 100% to 86.1% (5 of 36
  tasks), so that suite needs a look.
- **Fine-tuning did not improve the agent.** With thinking on, v2.1 ties base on the full set (−0.05 pts) and is
  2.2 pts lower on Verified (not significant).
  - Per item on Verified, base wins 29 tasks v2.1 loses and v2.1 wins 21 base loses.
  - Both now use the same tool mix, so v2's rigid pattern is gone; v2.1 just doesn't solve more tasks.
  - 486 self-play successes, mostly tasks base could already solve, weren't enough signal.
- **The full set is much harder than the Verified subset** (16.6 vs 23.2 for base). The full set keeps all three
  test cases per question; Verified is a cleaned 400-question subset.

**Caveats**
- **Subset:** our full-set number covers the 2,182 of 2,722 test cases LibreOffice can grade (gold reproducible,
  input not already passing), not all 2,722.
- **Harness version:** base and v2.1 agent suites ran on harness `5588f06fe3f7ec07`, which keeps thoughts in
  history and parses tool calls after the thought channel. Its non-thinking behaviour is unchanged. v1/v2 ran on
  `632cb9b5ca81e9a7`.
- **Dev proxy:** the agent dev set is ExcelForum-based and only a rough proxy for SpreadsheetBench. v2 beat base
  on it but lost on Verified.
- **Muse and Sheetpedia:** Muse stayed excluded (its terms couldn't be verified); Sheetpedia mining is still deferred.

**What would plausibly close the gap to 23.4**
- **RL instead of more SFT on easy self-play.** Spreadsheet-RL's gain came from RL on a thinking model: 12.0 → 23.4.
- **Harder self-play:** target the tasks base fails (pass@k with k ≥ 4) so the data adds new skills.
- **Larger tool budget:** more turns, and a summary read mode for wide sheets.

**Artifacts (Drive, `MyDrive/gemma-e4b-lattice/`):**
- `ckpts/v21-r64/checkpoint-30`: the selected adapter.
- `bench_v2/{base,v2.1,dev-*,dev21-*}.json.gz`: per-item outputs with thoughts.
- `report_v21/`: chart, CSV, summary.

## Benchmark results (v2, 2026-10-11)

![v2 benchmark comparison](benchmarks/benchmark_comparison_v2.png)

Base = `google/gemma-4-E4B-it`. v1 = the earlier LoRA (section below). v2 = LoRA r=64, 1 epoch, 224 steps over
11,481 rows (13.45M tokens, 60% supervised), final checkpoint chosen on dev sets only (`checkpoint-224`: math dev 92.0,
Excel dev 95.3, agent dev 40.9 vs 92.0 / 84.7 / 39.8 at step 150). All three models were measured on the rebuilt harness
(`colab/05_benchmark.py`, plan Phase −1 fixes):
- math-verify equivalence and no spreadsheet system prompt on math.
- 8k–12k thinking budgets with truncation tracked.
- Pinned, hashed item sets.
- LibreOffice 26.2 recalculation and sandboxed code execution.
- vLLM 0.31.

| Suite | n | Base | v1 | v2 | Δ v1 vs base | Δ v2 vs base |
|---|---:|---:|---:|---:|---:|---:|
| Math · GSM8K (thinking) | 1319 | 93.3% ±1.4 | 74.5% ±2.4 | **93.8%** ±1.3 | −18.8 [−21.2, −16.5] | +0.5 [−0.5, +1.4] |
| Math · GSM8K (no thinking) | 1319 | 92.2% ±1.4 | 86.3% ±1.9 | **92.3%** ±1.4 | −5.9 [−7.7, −4.1] | +0.2 [−0.6, +0.9] |
| Math · MATH-500 (thinking, pass@1 of 2) | 500 | **93.4%** ±2.0 | 50.8% ±3.8 | 91.4% ±2.2 | −42.6 [−46.2, −38.9] | −2.0 [−3.8, −0.2] |
| Math · MATH-500 (no thinking) | 500 | 75.8% ±3.8 | 66.2% ±4.2 | **78.0%** ±3.6 | −9.6 [−14.0, −5.2] | +2.2 [−0.6, +5.0] |
| Excel · formulas (synthetic v2, 46 families) | 300 | 41.7% ±5.6 | 79.7% ±4.6 | **95.7%** ±2.3 | +38.0 [+31.7, +44.0] | +54.0 [+48.3, +60.0] |
| ↳ held-out families (XNPV, NETWORKDAYS, two-way lookup, TEXTJOIN) | 48 | 35.4% | **81.2%** | 75.0% | | |
| Excel · openpyxl code (sandboxed) | 36 | 75.0% ±14.3 | 94.4% ±7.6 | **100%** | +19.4 [+2.8, +36.1] | +25.0 [+11.1, +38.9] |
| Excel · SpreadsheetBench-Verified 120 (single-shot, v1 protocol) | 120 | 16.7% ±6.7 | **25.8%** ±7.9 | 22.5% ±7.5 | +9.2 [+1.7, +16.7] | +5.8 [−1.7, +12.5] |
| Excel · SpreadsheetBench-Verified (tool-using agent, 10 turns) | 358 | **15.6%** ±3.8 | 0.8% ±0.9 | 13.1% ±3.5 | −14.8 [−18.7, −10.6] | −2.5 [−6.4, +1.4] |

±: 95% interval; brackets: paired-bootstrap 95% interval of the difference. Data:
[`benchmarks/results_v2.csv`](benchmarks/results_v2.csv), [`benchmarks/v2_summary.json`](benchmarks/v2_summary.json).
Regenerate with `uv run --with matplotlib python benchmarks/make_report_v2.py`.

**What it says**
- **v1's math collapse is fixed.** v2 matches base on GSM8K (both modes) and gains +2.2 on MATH-500 without
  thinking. MATH-500 with thinking is 2.0 pts below base, a small loss whose interval excludes zero.
- **Excel improved strongly where we can verify outputs exactly.** Synthetic formulas went 42 → 96 and openpyxl
  code 75 → 100. On held-out formula families v2 is 75.0 vs base 35.4, but below v1's 81.2 (n=48, so ±12 pts).
  PMT moved into training in v2, so it is no longer a held-out probe.
- **Real-world SpreadsheetBench did not improve.** Single-shot is +5.8 over base (interval includes 0) and
  below v1. With the agent, v2 is 2.5 below base (interval includes 0). Per-item check:
  - v2 acts on almost every task: 7 of 358 episodes end without a write, versus 116 for base.
  - It has narrowed to one pattern from the oracle trajectories: read a few rows, write one formula, fill it down.
    It never uses `write_range`, reads less context than base and sometimes overwrites cells it shouldn't.
  - Base wins 30 tasks v2 loses; v2 wins 21 base loses.
  - v1 scores 0.8% here because it answers without calling tools (329/358 episodes end on turn 1).

**Targets from [`plan/muse/V2_PLAN.md`](plan/muse/V2_PLAN.md) vs outcome**

| Target | Outcome |
|---|---|
| GSM8K ≥ 95.0 | Missed: 93.8 (base 93.3; Gemma 3 12B publishes 94.4) |
| MATH-500 ≥ 97.5 | Missed: 91.4. Base thinking is 93.4, so the stop rule (< 90) didn't trigger, but Qwen3-4B/8B thinking (97.0/97.4) stays out of reach |
| SpreadsheetBench agentic > 23.4 | Missed: 13.1 on the Verified subset (full set not run, see below) |
| Held-out formula families ≥ base; openpyxl at 100 | Met: 75.0 vs 35.4; openpyxl 100 |
| No metric below base | Missed: MATH-500 thinking −2.0 (significant), agent −2.5 (not significant) |

**Caveats**
- **Muse 1.3 Spark was not used.** Meta's terms on using its outputs for training couldn't be verified, so it was
  dropped per the plan rule. Sheetpedia formula mining was deferred.
- **No self-play data.** Agent self-play crashed on a malformed task file (fixed afterwards in
  `data/agent_data.py`), and the run went ahead without it to stay inside the ~100 CU budget. The agent data is the
  1,493 verified oracle trajectories only, which plausibly explains the narrow agent behaviour above.
- **The agent suite is the Verified subset, not the full benchmark.** The full SpreadsheetBench agentic suite
  (2,182 gradable tasks) was pinned but not run, which saved about 1 A100-hour. Our agent numbers are on the 358 of
  399 Verified tasks where LibreOffice reproduces gold and the untouched input fails. Published SpreadsheetBench
  numbers use the full set and their own agent harnesses (Spreadsheet Gym, Windows+Excel, OSX+LibreOffice), so
  the gray bars are context only.
- **Two harness patches landed after base's math suites ran.** They touch only the tool-call parser and agent
  workbook saving, not math scoring, and every agent and Excel suite for all three models ran on the same harness
  (hash `632cb9b5ca81e9a7`).
- **What v2 trained on (rows):**
  - Math (thinking on): self-distilled Gemma traces 2,421, OpenR1 520, OpenMathReasoning 273, DeepMath 7.
  - Real-world formulas (Spreadsheet-RL ExcelForum): 1,999.
  - Agent oracle trajectories: 1,493.
  - NL2Formula: 1,500. FinQA → sheet: 1,000. Synthetic Excel v2: 1,200.
  - Tool-calling (xLAM): 600. Replay: 468.
  - Everything was decontaminated against GSM8K test, MATH test and every SpreadsheetBench instruction.

**Artifacts (Drive, `MyDrive/gemma-e4b-lattice/`):**
- `ckpts/v2-r64/`: final adapter = `checkpoint-224`.
- `bench_v2/{base,v1,v2,dev-*}.json.gz`: full per-item outputs.
- `bench_v2/sets/`: pinned item sets.
- `report_v2/`: chart, CSV, summary.

**Next steps if continuing:**
- Run self-play (now fixed) and add varied oracle routes (`write_range`, multi-sheet reads) to fix the agent pattern.
- Run the full agentic suite for a protocol-matched published comparison.
- Check whether the MATH-500 thinking drop comes from the OpenR1-style traces versus Gemma's own.

## Benchmark results (v1, 2026-10-11)

![Benchmark comparison](benchmarks/benchmark_comparison.png)

Base = `google/gemma-4-E4B-it` before finetuning (the initial run). v1 = base + LoRA r=64, 1 epoch on 8,596 rows
(math 3.5k, real-world formulas 3.5k, synthetic Excel 1.6k). Both measured with the same harness,
`colab/05_benchmark.py`: greedy decoding, thinking off, same system prompt, Colab A100.

| Suite | n | Base | v1 | Δ (pts) |
|---|---:|---:|---:|---:|
| Math · GSM8K (test sample) | 250 | **92.4%** ±3.3 | 78.0% ±5.1 | −14.4 |
| Math · MATH-500 (sample; `\boxed` or "answer is") | 150 | **60.0%** ±7.8 | 48.7% ±8.0 | −11.3 |
| Excel · SpreadsheetBench-Verified (real-world, all target cells) | 120 | 17.5% ±6.8 | **25.0%** ±7.7 | +7.5 |
| ↳ cell-level accuracy | 120 | 24.0% | **38.6%** | +14.6 |
| Excel · formulas (synthetic, LibreOffice recalc) | 192 | 57.3% ±7.0 | **93.8%** ±3.4 | +36.5 |
| ↳ held-out formula families (never trained) | 48 | 68.8% | **75.0%** | +6.2 |
| Excel · openpyxl code (exec + recalc + format checks) | 30 | 66.7% ±16.9 | **100%** | +33.3 |

> **Caveat (harness audit, 2026-10-11):** the math scores are lower bounds for both models. MATH-500 equivalence is
> string-based (no `math-verify`), math prompts carried the spreadsheet system prompt, and truncated generations
> weren't tracked. The base-vs-v1 *direction* holds. The v2 section above re-measures base and v1 on the fixed
> harness and supersedes these numbers.

±: 95% interval. Full data: [`benchmarks/results.csv`](benchmarks/results.csv) (ours + published models with
protocol and citation) and [`benchmarks/results_breakdown.csv`](benchmarks/results_breakdown.csv) (per formula
family). Regenerate the chart and CSVs with `uv run --with matplotlib python benchmarks/make_report.py`.

**What it says**
- Excel improved: real-world SpreadsheetBench tasks +7.5 pts (cells +14.6), openpyxl code 67% → 100%.
- In-distribution synthetic formulas hit 100% because they share templates with training. The held-out
  families (+6.2) are the honest generalization signal. `PMT` regressed from 100% to 0% (argument order scrambled),
  so the narrow templates caused forgetting.
- Math regressed. The model copied the terse style of the GSM8K/MathInstruct reference answers (`<<..>>`, `####`,
  "The answer is X"), so its responses are about 6× shorter than base and lose its long chain-of-thought.
  Strict `\boxed{}`-only MATH-500 drops to 16.0%.
- v2 plan: self-distilled math answers (base model's own correct chain-of-thought), a smaller and more varied
  synthetic share, and financial functions (PMT/FV/NPV). Re-run this exact suite.

**Published models (context only, not re-run).** The chart's gray bars come from the Qwen3 (arXiv 2505.09388),
Qwen2.5 (2412.15115), Gemma 3 (2503.19786) and Spreadsheet-RL (2605.22642) reports. They use different
prompts, shot counts and decoding. Their SpreadsheetBench numbers come from a multi-turn tool-using agent on the
full benchmark, while ours is single-shot formula answers on a 120-task Verified subset. Don't read them as
head-to-head rankings. Google's Gemma 4 E4B card publishes no GSM8K or MATH-500 scores.

**Harness notes.** Before scoring any model, every gold answer must pass the synthetic suite (`--validate-srl`
prints `ALL PASS`). SpreadsheetBench tasks are kept only if LibreOffice 24.2 reproduces the gold values from the
gold formulas (206/266), and 120 are sampled. A first base run made before five harness fixes (`_xlfn.` prefixes,
recalc filename collisions, `OUTPUT_PATH` rewriting, `;` separators, GSM8K answer extraction) was discarded.

## Locked decisions
- Base: `google/gemma-4-E4B-it` (Apache-2.0, 4.5B effective / 8B total, 42 layers, 128K ctx, vision ~150M kept, audio dropped)
- Math: spreadsheet-math + school-to-undergrad
- Excel: formulas/debugging + openpyxl codegen + analysis/charts + VBA/Macros (all four)
- LoRA: r=64 alpha=64, targets q,k,v,o,gate,up,down + mm_projector trainable, vision encoder frozen
- Offline: GGUF Q4_K_M + mmproj + llama.cpp sidecar (fallback transformers 4-bit if Gemma-4 vision unsupported)
- Quota: Pro 200 CU left, pilot-first, fallback L4/T4, checkpoint to Drive
- Licenses: anything OK for research (manifest tracks NC/GPL rows for later commercial ablation)

## Layout
```
colab/
  00_bootstrap.py      # Cell 0: GPU check, install, HF auth, processor smoke test
  01_dataset.py        # Mix + format to Gemma-4 chat, image-first
  02_train_lora_r64_keep_image.py  # TRL SFTTrainer, quota-safe
  03_eval.py           # Math + formula + openpyxl exec + vision
  04_export_gguf.py    # Merge + GGUF Q4_K_M + mmproj
  05_benchmark.py      # Execution-verified benchmark (base vs adapter)
  06_compare.py        # Base vs finetuned table
  pilot_cells.md       # Colab runbook
data/
  dataset_manifest.json
  build_srl.py         # Spreadsheet-RL workbooks -> real-world formula SFT rows + benchmark
  excel_tasks.py       # Verifiable synthetic formula/openpyxl tasks (train + bench)
  lattice/             # Lattice assistant data: gen_commands, gen_sheet_qa, gen_howto, gen_excelforum, build_mix, final_mix
  lattice/snapshot/    # generated training data (lattice-train-out.tar.xz, unpacked to ~/data/lattice-train/out)
benchmarks/
  results.csv, results_breakdown.csv, benchmark_comparison.png, make_report.py
lattice_harness/       # Python reference harness for Lattice's MCP tools (prompt, observations, docs index, trajectories)
eval_lattice/run_eval.py  # Lattice suites: cmd, qa, excelforum, docs, script
evalkit/               # vLLM / HF generation engines, run_and_exit
agent/                 # spreadsheet tools for the SpreadsheetBench agent
colab/lattice_{setup,chain,lib,tier}.sh  # resumable GPU chain for the Lattice round (outputs on Drive)
colab_upload/          # bundles for the Colab upload cell (current: lattice_round2.txz, md5 494e2b2418c66b3174c7068c5545680d)
scripts/               # bootstrap_workspace.sh (new machine), bench_runtime.py (runtime benchmark), make_golden.py
workspace/             # workspace root config + Claude Code memory, restored by bootstrap_workspace.sh
plan/                  # lattice/ASSISTANT_PLAN.md, muse/V2_PLAN.md, muse/EXECUTION_PLAN.md
offline-app/
  system_prompt.md
  tool_schema.json
  README.md
mcp.json.snippet       # Add colab-mcp to opencode.json alongside railway
requirements-colab.txt
```

## Quota-safe runbook (200 CU)
1. Pilot 200 rows on A100 (~0.5 CU, 15-20 min). Validate VRAM for r=64 + image@280.
2. Full ~10k rows 1 epoch (~25-45 CU). Ckpt every 500 steps to `/content/drive/MyDrive/gemma-e4b-lattice/ckpts`.
3. If A100 exhausts: resume same ckpt on L4 (seq 3072, image@140-280, accum 32). T4 last resort (freeze projector).
4. No sweeps. Early-stop on plateau. Single r=64 run.

## xlsx-skill compliance
Training includes modern Excel (`XLOOKUP`, `FILTER`, `LET`, `LAMBDA`) for real-Excel target, but **eval harness that uses LibreOffice `recalc.py` must use Excel-2007-era subset** (`SUMIFS`, `INDEX`/`MATCH`, `IFERROR`, `SUMPRODUCT`, `_xlfn.*` prefixed only for 6 allowed). `XLOOKUP`/`FILTER`/`UNIQUE`/`SEQUENCE` never pass LibreOffice recalc — test those by string-match + Excel-semantics review, not recalc.

See `colab/03_eval.py` and `data/synthetic_openpyxl_tasks.py`.

## Colab notebook
Use https://colab.research.google.com/drive/1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM?usp=sharing
Runtime -> Change runtime -> A100, High-RAM. Paste cells in order 00->04. You run browser login, agent drives via colab-mcp.

## Licenses
See `data/dataset_manifest.json`. NC/GPL rows flagged `commercial_ok:false` for later ablation.
