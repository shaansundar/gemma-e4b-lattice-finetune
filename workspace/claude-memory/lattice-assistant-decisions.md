---
name: lattice-assistant-decisions
description: "Owner decisions (2026-10-11) for baking the fine-tuned Gemma into the Lattice spreadsheet app as an in-app assistant"
metadata:
  type: project
---

Goal: the fine-tuned model ships inside Lattice (Rust spreadsheet, ~/code/Lattice/lattice, v0.5.0 alpha) as its in-app AI
(closes Lattice gap #22). Decisions by the user, 2026-10-11:
- Base checkpoint: **v2** (not v2.1). User believed v2.1 dropped broadly; actually mixed (better MATH-500/agent, worse openpyxl/single-shot) — told once, user's call stands.
- Jobs: workbook agent, formula assistant, data Q&A/insights, Lattice how-to + lattice-cli/MCP scripting help.
- Min hardware: 8 GB RAM CPU-only → tiered: E4B for 16 GB+/GPU, fine-tuned Gemma-4-E2B for low-end (app picks at startup).
- Autonomy: apply directly (one undo step); confirm file/app/window commands and sheet deletion.
- Thinking: router (on for multi-step agent + math, off for quick formula help/Q&A).
- Runtime: decide after benchmarking llama.cpp sidecar vs in-process Rust (candle/mistral.rs) on an 8 GB CPU-only profile.
- Training data licence: keep v2's mix incl. CC-BY-SA (attribute in Lattice ATTRIBUTION.md with the model row).
- Language: English only. Platforms: desktop only (web/WASM stays model-free).
- Scope: model + harness + in-app integration in the lattice repo (follow its CLAUDE.md/AGENTS.md: everything is a command,
  never-crash, Rust only, xtask ci, ATTRIBUTION for assets, no large binaries committed).
- Budget: ~60 Colab CU.
Lattice surface: 315 commands (~15K tok), 501 functions (~23K tok), MCP 22 tools, CLI 10 subcommands, control protocol ~25 methods.
Design stance: train tool schema + core ~50 commands + Lattice-verified behaviour; long tail via list_commands/list_functions lookup
(catalog changes every release).

- Model delivery (2026-10-12): users download models IN THE APP (Assistant pane setup screen: both models, device-recommended
  one badged, pros/cons); source = public Google Drive links for now, later the owner's own backend (licensing + payments).
  Runtime llama.cpp `llama-server` is BUNDLED in the app (not downloaded). HTTPS via one small crate (ureq + rustls).

**Why:** model is redistributed in a desktop app for all users, incl. low-end machines.
**How to apply:** every design/training choice for the Lattice assistant follows these; re-ask only if new facts contradict them.

Related: [[v2-execution-state]], [[colab-mcp-workflow]]
