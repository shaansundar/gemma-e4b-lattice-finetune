# Lattice in-app assistant — plan

Bake the fine-tuned Gemma into Lattice (desktop builds) as its built-in AI: workbook agent, formula assistant, data
Q&A, and Lattice how-to/scripting help. Closes Lattice gap #22. Owner decisions: memory `lattice-assistant-decisions`.

## Decisions (owner, 2026-10-11)

| Topic | Decision |
|---|---|
| Base checkpoint | v2 (E4B, `ckpts/v2-r64/checkpoint-224`) |
| Tiers | E4B for 16 GB+/GPU machines; fine-tuned Gemma-4-E2B for 8 GB CPU-only; app picks at startup |
| Autonomy | Apply directly, one undo step per request; confirm file/app/window commands and sheet deletion |
| Thinking | Router: on for multi-step agent work and math, off for formula help and quick Q&A |
| Runtime | Benchmark llama.cpp sidecar vs in-process Rust (candle / mistral.rs) on an 8 GB CPU-only profile, then pick |
| Data licence | v2's mix incl. CC-BY-SA, attributed in Lattice `ATTRIBUTION.md` next to the model row |
| Language / platforms | English; desktop only (web/WASM build stays model-free) |
| Scope | Model + harness + integration in the lattice repo |
| Budget | ~60 Colab CU |

## Lattice surface the model works with (lattice-cli 0.5.0)

- 315 engine commands (`home.*` 63, `data.*` 32, `formulas.*` 27, `edit.*` 26, …), each with a params doc (~15K tokens).
- 501 worksheet functions with signatures (~23K tokens).
- MCP: 21 tools, ~4.8K tokens of schema (`execute_command`, `list_commands`, `inspect_workbook`, `read_range`,
  `write_range`, `set_cell`, `get_cell`, `evaluate_formula`, `select`, `format_range`, `insert_chart`, `create_table`,
  `sort_range`, `filter`, `open/save/new_workbook`, `undo`, `redo`, `screenshot`, `list_functions`).
- CLI (10 subcommands incl. `run` scripts) and control protocol (~25 methods) — documentation knowledge for how-to.

## Harness design

**One tool layer.** The in-app assistant implements `lattice_mcp::Backend` over the live `SheetApp` session and sends
each model tool call through `Server::handle_line`. Training data, evals and the shipped app all use the same 21 MCP
tools and the same engine, so behaviour can't drift between them.

**What the model learns vs looks up.**
- Learned in weights: the MCP tool names/arguments and multi-step usage; the ~50 everyday commands (formatting, fill,
  sort/filter, tables, charts, pivots, names, data cleanup); Lattice's real function set (only write functions Lattice
  has); when to look something up.
- Looked up at runtime: `list_commands(search)` and `list_functions(search)` for the long tail; a `lattice_docs(search)`
  tool over a docs index built from `docs/{cli,mcp,control-protocol}.md` + README for how-to/scripting answers. Generated
  from the binary at build time, so a new Lattice release updates lookups without retraining.

**Prompt budget (CPU-first).** Fixed prefix = system prompt + compact tool schemas (terse descriptions; full ones stay
for external MCP clients), KV-cached once per app session (persisted per model version where the runtime allows).
Per request: a context block (active sheet, selection, used range, headers + a few rows) + the user message.

**Router.** Entry point decides first (formula bar / cell help → thinking off; chat pane → classifier); in the chat pane
a cheap rule (imperative edit verbs, multi-step, math) turns thinking on. Both modes are trained.

**Guardrails.** Edits apply directly and are wrapped as one undo step per request. Confirm before: `file.*`, `app.*`,
`window.*`, `sheet.delete`, `open_workbook`, `save_workbook`, `new_workbook`. Hard caps on steps per request and on
cells written per call (never-crash: hostile sizes).

## Training data (verified on Lattice's own engine)

All rows are executed against headless Lattice (`lattice-cli mcp`) and kept only when the resulting workbook state is
correct (values via `read_range`/`get_cell`, formats/charts/tables via `inspect_workbook`/`get_cell` style).

1. **Re-expressed agent trajectories:** regenerate the varied oracle + data-movement trajectories directly in MCP tool
   calls on ExcelForum train workbooks; keep only those Lattice verifies.
2. **Command usage:** templated NL requests for the ~50 core commands (with paraphrases and sheet variations) → tool
   calls; verified by inspecting state.
3. **Lookup behaviour:** long-tail requests where the right move is `list_commands` / `list_functions` first.
4. **Formula assistant:** NL → formula and explain/fix, verified by `evaluate_formula`; drop functions Lattice lacks.
5. **Data Q&A:** questions over sheet data, answers computed by Lattice, phrased in prose.
6. **How-to / scripting:** Q&A grounded in Lattice docs via `lattice_docs`; `lattice-cli run` scripts verified by running them.
7. **Replay** (v2 recipe): self-distilled math traces, synthetic Excel, NL2Formula, FinQA, tool-calling — to keep v2's skills.

## Phases

| # | Phase | Where | Cost |
|---|---|---|---|
| 0 | Harness spec: compact schemas, prompt, context block, router + guardrail rules, docs index | local | 0 CU |
| 1 | Data generators + Lattice verifier (headless MCP), datasets 1–6 | local (Mac CPU) | 0 CU |
| 2 | Train E4B (continue v2) and E2B (v2 recipe + Lattice data) | Colab A100 | ~25 CU |
| 3 | GGUF export + quantization; runtime benchmark on 8 GB CPU-only profile; pick runtime | local | 0 CU |
| 4 | Evals: Lattice agent/formula/Q&A/how-to suites (local, shipped runtime) + math/Excel regressions (Colab) | both | ~25 CU |
| 5 | Lattice integration: assistant crate, pane, runtime manager, in-process Backend, guardrails, router, packaging, tests | lattice repo | 0 CU |
| 6 | Report + docs (README here; Lattice `docs/` + gap #22 update) | local | 0 CU |

Reserve ~10 CU for one corrective iteration.

## Open risks

- 8 GB CPU-only speed: E2B Q4 on 4 cores ≈ 10–20 tok/s decode; thinking-mode agent steps stay slow → router matters.
- Lattice is alpha: commands change between releases → lookups regenerate per build; trained command set is the stable core.
- Gemma-4 support in the in-process Rust runtimes is unproven → benchmark decides.
- Model files can't live in the lattice repo (no large binaries): fetched at packaging time (like craft-fonts), with an
  `ATTRIBUTION.md` row (Gemma terms + training-data attributions).
