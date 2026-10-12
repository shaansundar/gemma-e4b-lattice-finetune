# Execution Plan — Gemma-4-E4B Math + Excel Finetune (Muse)

## 0. Goal
Finetune `google/gemma-4-E4B-it` to work wonderfully in mathematics and Excel
(formulas, reading/writing xlsx, chart creation) and package it with a
spreadsheet app for fully offline AI use. Train in Google Colab via colab-mcp,
stay inside the user's Colab subscription quota.

## 1. Locked decisions
- Base: `google/gemma-4-E4B-it` (Apache-2.0, 4.5B effective / 8B total, 42 layers,
  128K ctx, vision ~150M KEPT, audio ~300M DROPPED).
- Math scope: spreadsheet-math + school-to-undergrad.
- Excel scope (all four): formulas/debugging, openpyxl codegen, analysis/charts,
  VBA/Macros.
- Method: LoRA r=64 alpha=64 dropout=0.05 on Colab Pro A100; fallback L4/T4.
- Vision: keep image (image-before-text, budgets 140/280/560).
- Licenses: anything OK for research; NC/GPL rows flagged for later ablation.
- Offline: GGUF Q4_K_M + mmproj + llama.cpp sidecar (fallback transformers 4-bit).
- Quota: Pro, 200 CU remaining. Pilot-first. No sweeps.
- Client: Opencode primary, Gemini CLI backup. colab-mcp connected.

## 2. Colab notebook
https://colab.research.google.com/drive/1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM?usp=sharing
Runtime: A100 + High-RAM. Drive mounted. HF token ready (gated Gemma accepted).

## 3. Dataset mix (~10k full / 200 pilot)
Math 35 / spreadsheet-formula 35 / openpyxl-charts-VBA 20 / vision 10.
See `data/dataset_manifest.json` (API-verified licenses):
- Math MIT: `openai/gsm8k`, `meta-math/MetaMathQA`,
  `microsoft/orca-math-word-problems-200k`, `EleutherAI/hendrycks_math`,
  `TIGER-Lab/MathInstruct`; CC-BY-4.0: `nvidia/OpenMathInstruct-2`.
- Spreadsheet: `KAKA22/SpreadsheetBench-v2` (MIT anchor),
  `Spreadsheet-RL/Spreadsheet-RL` (CC-BY-SA-4.0),
  `Longitude-Labs/bluefin-release` (CC-BY-NC-4.0, commercial_ok:false).
- Vision: `lmms-lab/DocVQA` (Apache-2.0), `HuggingFaceM4/ChartQA` (GPL-3.0,
  commercial_ok:false).
- Synthetic: `data/synthetic_openpyxl_tasks.py` (templated openpyxl/chart tasks).
Format: Gemma-4 chat system/user/assistant, strip prior thought, image-first,
`enable_thinking=True` for math. Seq 6144 A100 / 3072 L4.

## 4. LoRA config (keep-image, quota-safe)
- Load bf16 + flash_attention_2 + device_map=auto, grad-checkpointing.
- Freeze vision encoder; train mm_projector + LLM LoRA.
- Targets: q,k,v,o,gate,up,down. 8-bit paged Adam, lr 1.5e-4 cosine, warmup 0.03.
- Batch 1 + accum 16 (A100) / accum 32 (L4). 1 epoch. Save every 500 to
  `/content/drive/MyDrive/gemma-e4b-lattice/ckpts`. Sampling eval:
  temp=1.0 top_p=0.95 top_k=64.

## 5. Runbook (quota: pilot ~0.5 CU, full ~25-45 CU)
Paste cells from `colab/pilot_cells.md` in order:
0. GPU + Drive + deps + HF login + processor smoke (~2 min).
1. Synth 2000 + pilot mix 200 rows (`01_dataset.py --pilot`).
2. Pilot train to `ckpts/pilot-r64` (`02_train_lora_r64_keep_image.py`).
   OOM -> `--seq 4096`. A100 exhaust -> L4 resume `--resume <ckpt>`.
3. Eval smoke + pilot eval (`03_eval.py --smoke`, then `--model ... --n 30`).
STOP. Report GPU, MIX ROWS, loss, smoke lines. Full 10k + `04_export_gguf.py`
only after pilot review.

## 6. Eval gates (xlsx-skill safe)
- Math: GSM8K/MATH samples, exact-match.
- Formulas: LibreOffice-safe subset only (`SUMIFS`, `INDEX`/`MATCH`, `IFERROR`,
  `SUMPRODUCT`, `_xlfn.*` six); modern (`XLOOKUP`/`FILTER`/`LET`/`LAMBDA`)
  by string-match, NEVER recalc.
- openpyxl exec harness: run snippet in tmp, reopen two-pass, require `=formula`
  present (no hardcoded totals). `.xlsm` keep_vba=True (preserve, not execute).
- Vision: 20 chart/screenshot rebuilds, human 0/1 + edit distance.

## 7. Export + offline app
- Merge LoRA -> bf16 -> GGUF Q4_K_M + mmproj (`04_export_gguf.py`).
- If llama.cpp lacks Gemma-4 vision: ship merged safetensors + 4-bit instead.
- App: localhost llama-server `-c 6144`, system prompt + tool schema
  (`generate_formula`, `generate_openpyxl_script`, `explain_error`).
  See `offline-app/`.

## 8. MCP auth status
- `~/.config/opencode/opencode.json`: colab-mcp type=local command=[colab-mcp]
  enabled, timeout 30000. `opencode mcp list`: colab-mcp + railway connected.
- colab-mcp pre-installed via `uv tool install` (Python 3.13 env).
- This agent session has no colab-mcp functions: user pastes cells manually
  until a restarted session exposes them. OAuth in browser on first tool use.

## 9. Risks
- llama.cpp Gemma-4 vision lag -> transformers fallback (+size, needs Python).
- NC/GPL training lineage taints commercial distribution -> keep manifest,
  ablate before ship.
- Image tokens blow seq len -> pilot validates VRAM before full burn.

## 10. File map
- `colab/00_bootstrap.py`, `01_dataset.py`, `02_train_lora_r64_keep_image.py`,
  `03_eval.py`, `04_export_gguf.py`, `pilot_cells.md`
- `data/dataset_manifest.json`, `synthetic_openpyxl_tasks.py`
- `offline-app/system_prompt.md`, `tool_schema.json`, `README.md`
- `requirements-colab.txt`, `mcp.json.snippet`, `scripts/verify_local.py`
- Status: `scripts/verify_local.py` = VERIFY PASS (7 py OK, 3 json OK,
  synth 20 rows OK, eval smoke OK via uv).
