# Offline spreadsheet app — Gemma-E4B-Lattice bundle

Primary: GGUF `Q4_K_M` + `mmproj` + llama.cpp server sidecar, localhost only, no network.
Fallback (if llama.cpp lacks Gemma-4 vision): merged-bf16 safetensors + transformers + bitsandbytes 4-bit, Python sidecar.

## Runtime
- llama.cpp server: `./llama-server -m gemma-e4b-lattice-q4_k_m.gguf --mmproj mmproj-gemma-e4b.gguf -c 6144 --port 8080`
- App calls `http://127.0.0.1:8080/v1/chat/completions` with `system_prompt.md` + `tool_schema.json` functions.
- Image inputs: chart/screenshot PNG as base64, placed BEFORE text (Gemma-4 order). Budget 280 default, 560 for OCR.

## Gates before ship
- Eval report passes: formula safe-subset recalc clean, modern string-match, 30 openpyxl exec pass, 20 vision rebuilds reviewed.
- RAM: Q4_K_M text ~4-5GB + mmproj ~0.3GB. Test on target laptop CPU.
- No network calls in app. Model files versioned.

## xlsx execution sandbox
Generated openpyxl code runs in temp dir, writes to temp .xlsx, reopened two-pass (`data_only=False` for formulas, `data_only=True` after recalc for values). Never save over a `data_only` workbook. `.xlsm` uses `keep_vba=True` (preserves, cannot execute).

## v2: agent tools and the thinking router
- **Agent mode** (`agent_tools.json`): the model edits the open workbook through six native Gemma-4 tool calls
  (`list_sheets`, `read_range`, `write_cell`, `write_range`, `fill_formula`, `recalculate`), the same tools it was
  trained and benchmarked with (`agent/spreadsheet_agent.py`). The app executes each call against the workbook,
  returns the tool output, and repeats until the model answers without a tool call (cap 10 turns).
  Stop generation on `<|tool_response>` and `<turn|>`.
- **Thinking router**: enable thinking (`<|think|>` in the system turn / `enable_thinking=True`) for math and
  multi-step numeric questions; keep it off for formula writing, agent edits and code, which v2 was trained to answer
  without a thinking channel. Thinking answers arrive as `<|channel>thought ... <channel|>answer` — show only the
  part after `<channel|>`.
- Sampling: thinking on → temperature 1.0, top_p 0.95, top_k 64; agent / formulas → greedy (temperature 0).
