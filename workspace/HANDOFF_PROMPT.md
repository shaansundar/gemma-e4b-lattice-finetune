I've moved this workspace from my 16 GB MacBook to a Mac Studio (M4 Max, 64 GB). Continue the Lattice assistant work from where the previous session stopped on 2026-10-12.

Context
- Workspace: ~/code/Lattice holds two repos:
  - lattice/: the Rust spreadsheet app, branch feat/in-app-assistant.
  - gemma-e4b-lattice-finetune-/: training, evals and Colab scripts (a private repo).
- Data lives in ~/data/lattice-train.
- Read these first:
  - the "Handoff" and "Lattice assistant round" sections of gemma-e4b-lattice-finetune-/README.md;
  - your memory index, MEMORY.md, especially lattice-assistant-progress, lattice-assistant-decisions and colab-mcp-workflow;
  - lattice/CLAUDE.md, whose rules apply to any Lattice change.
- If your memory is empty, the setup script hasn't run yet. Run it (step 1), then read the memory files.

1. Verify the setup
- Run gemma-e4b-lattice-finetune-/scripts/bootstrap_workspace.sh. It's safe to re-run, and every line of its final status block should say "ok".
- If the GGUFs are missing, they're on Google Drive. Put them in ~/data/lattice-train/gguf/:
  - My Drive/gemma-e4b-lattice/gguf/lattice-e4b-Q4_K_M.gguf (5.3 GB)
  - My Drive/gemma-e4b-lattice/gguf/lattice-e2b-Q4_K_M.gguf (3.4 GB)
- You may download those two files through Chrome. Otherwise tell me and I'll do it.
- Check that both repos are clean and in sync with origin, and that `cargo xtask ci` passes in lattice/ on this machine.
- Give me a short status before moving on.

2. Runtime benchmark: llama.cpp vs mistral.rs (the next task)
- Use scripts/bench_runtime.py as described in item 1 of the README's "What's next":
  - Run both GGUFs, CPU-only with --threads 4 and on Metal with --gpu.
  - Save the JSON results under benchmarks/.
- Nobody has tried mistral.rs with Gemma-4 GGUFs. If it won't load them, record the error and move on rather than spending hours on it.
- Run the end-to-end `ask` example with a few real requests on each tier.
- The M4 Max is much faster than the 8 GB laptops the E2B tier targets, so treat its CPU numbers as a best case.
- Then add a "Runtime benchmark" section to the README with the results and a recommended runtime for the app, and tell me the recommendation.

3. Ask me before you
- host or package the model files (where they go is still undecided);
- start anything on a Colab GPU (it costs compute units);
- download anything besides the two GGUFs;
- commit or push.

Keep your memory up to date as you go. Whenever it changes, copy it into gemma-e4b-lattice-finetune-/workspace/claude-memory/ so the next machine gets it.
