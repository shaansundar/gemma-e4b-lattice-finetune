---
name: lattice-assistant-progress
description: "State of the Lattice in-app assistant build (2026-10-12): what exists in each repo, Colab chain, what's left"
metadata:
  type: project
---

Training repo (~/code/Lattice/gemma-e4b-lattice-finetune-): lattice_harness/ (Python reference harness: mcp_client, backend
observations, prompt w/ compact tool list, docs_index, trajectory), data/lattice/ generators (gen_commands 48 fams, gen_sheet_qa
17, gen_howto, gen_excelforum, build_mix, final_mix), eval_lattice/run_eval.py, colab/lattice_{setup,chain}.sh,
colab/check_lattice_render.py, scripts/make_golden.py. Data in ~/data/lattice-train/out (lattice_mix.jsonl 4,160 rows ~6.6M tok;
lattice_disagreements.jsonl = 565 Lattice-vs-Excel mismatches, some real Lattice bugs). Bundle colab_upload/lattice_round.txz.
Design: no native tool declarations — 15 tools listed in the system prompt (~750 tok); observations compact.

Lattice repo (~/code/Lattice/lattice, branch feat/in-app-assistant, uncommitted): engine history.squash + DocState::squash_history_since;
mcp check_arguments pub; new crate crates/assistant (L6; xtask layers chains mcp→assistant, assistant→ui-egui): pyfmt, observe,
prompt (SYSTEM const), parse, docs (BM25 over embedded docs), harness, chat (Gemma-4 template port, md5-matched to HF), runtime
(llama-server sidecar, hand-written HTTP/SSE), agent (pollable Run, confirmations, MAX_STEPS 10), router (thinking + tier),
install (with_session, locate assets, LATTICE_ASSISTANT_DIR); ui-egui assistant_pane (desktop-only), assistant.toggle/ask
commands, Home ribbon Assistant button (Icon::Sparkle); snapshot example --ui-cmd; docs/assistant.md, architecture, gaps #22.
Gates: 260 tests pass, clippy -D warnings clean, layers OK, wasm check OK, assets OK.

Colab (A100) chain: COMPLETE 2026-10-12 11:04 UTC (resumable chain; first run lost to a recycle 2026-10-11). Outputs on Drive
gemma-e4b-lattice/: lattice_eval/{v2,e2b-base,lattice-e4b,lattice-e2b}.json.gz, bench_v2/{lattice-e4b,lattice-e2b,e2b-base}.json.gz,
gguf/lattice-e4b-Q4_K_M.gguf (5.3 GB, from ckpts/lattice-e4b/checkpoint-120) and lattice-e2b-Q4_K_M.gguf (3.4 GB, checkpoint-158).
Results (n: cmd 288, qa 96, excelforum 100, docs 36, script 40; held-out cmd 24 / qa 12):
  E4B v2 → lattice-e4b: cmd 0→89.9 (held-out 62.5), qa 2.1→85.4 (58.3), excelforum 0→35, docs 16.7→66.7, script 0→85.
    Math thinking: GSM8K 93.8→93.6 (base 93.3), MATH-500 91.4→93.2 (base 93.4): no regression.
  E2B base → lattice-e2b: cmd 0→87.2 (50.0), qa 6.3→83.3 (58.3), excelforum 0→30, docs 25→52.8, script 0→90.
    Math thinking: GSM8K 90.9→89.7, MATH-500 89.4→82.8 (−6.6, real regression; dev math_dev didn't catch it).
  Baselines make ~0 tool calls (never saw Lattice's tool format), so the 0s measure format, not only skill.
  Weak families: tab_color, fix_formula, q_growth, totals_row, header_style, title_merge; excelforum 30–35%.
Git (2026-10-12): Lattice branch feat/in-app-assistant committed + pushed (a24bbe3, github.com/shaansundar/lattice, public
repo, no PR). Training repo is now git: github.com/shaansundar/gemma-e4b-lattice-finetune (private); it holds the handoff
(README "Handoff"), scripts/bootstrap_workspace.sh (new-machine setup), workspace/root (workspace .claude/.mcp.json) and
workspace/claude-memory (copy of this memory dir; re-copy + commit when memory changes), data/lattice/snapshot (generated data).
Owner is moving to a Mac Studio (M4 Max, 64 GB).
Left: runtime benchmark (llama.cpp vs mistral.rs; GGUFs come from Drive gguf/), release packaging of model + llama-server
(hosting location undecided; E4B 5.3 GB exceeds GitHub's 2 GB asset cap), ATTRIBUTION rows, PR from feat/in-app-assistant.
Optional: E2B math fix run (more math replay / lower LR) needs another A100 session.

Related: [[lattice-assistant-decisions]], [[colab-mcp-workflow]]
