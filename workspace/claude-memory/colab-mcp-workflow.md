---
name: colab-mcp-workflow
description: "How to drive the user's Colab via colab-mcp reliably (secrets, timeouts, file transfer, env quirks)"
metadata:
  node_type: memory
  type: reference
  originSessionId: dc561200-7e49-4f26-ac10-8115c6b7552d
  modified: 2026-10-10T20:52:02.034Z
---

Driving Colab through colab-mcp (Claude Code, user scope; notebook 1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM):
- Colab secrets (`userdata.get`) only resolve when the user runs the cell from the UI; have them run a login cell, then export `get_token()` into `os.environ["HF_TOKEN"]` so `!` subprocesses are authenticated.
- `run_code_cell` aborts client-side after 1800s of silence; the cell keeps running. Launch long jobs with `nohup python -u ... > log &` and poll with short cells; `grep | tee` pipes buffer all output until exit.
- No git remote / Drive sync locally: push scripts via `%%writefile` cells and verify md5 (content rstrip'd) against local files.
- Colab env (Oct 2026): transformers 5.x (no `warmup_ratio`, `group_by_length` → `train_sampling_strategy`), must `pip uninstall torchao` (0.10 breaks peft), apt LibreOffice is 24.2 (no XLOOKUP/FILTER).
- Idle A100 burns CU — tell the user when a pause is long.
- vLLM 0.31 can hang interpreter exit after a script's work is done (2026-10-11: 40 min idle A100). Every vLLM script ends with
  `evalkit.engine.run_and_exit(main)` (os._exit + kill children). In chains, also watch for "output written but process alive, GPU 0%".
- The auto-mode classifier blocks `kill` of Colab processes from colab-mcp cells; ask the user to run it (or grant permission).
- A nohup background job doesn't count as activity: with no cell executing, Colab recycled the runtime ~90 min after my last
  poll (2026-10-11 22:46 UTC, during a usage-limit pause) and /content was lost. Now: chain outputs live on Drive and steps
  skip when done (colab/lattice_chain.sh), and the user runs a launcher cell that stays in the foreground monitoring the log;
  I read its progress with get_cells(includeOutputs) since my own cells queue behind it.

Related: [[gemma-finetune-v1-results]]
