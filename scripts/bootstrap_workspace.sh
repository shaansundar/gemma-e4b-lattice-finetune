#!/usr/bin/env bash
# Sets up the Lattice workspace on a new Mac (handoff, 2026-10-12; see README "Handoff"). Safe to re-run: each step is
# skipped when its result is already there. Run it from this repo's clone at ~/code/Lattice/gemma-e4b-lattice-finetune-.
#
#   scripts/bootstrap_workspace.sh [--skip-srl] [--skip-runtime] [--skip-build]
#
# Layout it builds (same as the old machine, so paths in scripts, docs and Claude's memory stay valid):
#   ~/code/Lattice/                       workspace root: .claude/ (graft skill + hooks), .mcp.json, .gitignore, .ignore
#   ~/code/Lattice/lattice                github.com/shaansundar/lattice, branch feat/in-app-assistant
#   ~/code/Lattice/gemma-e4b-lattice-finetune-   this repo
#   ~/data/lattice-train/{out,srl,runtime,gguf}  generated data, Spreadsheet-RL workbooks, llama.cpp + mistral.rs, models
#   ~/.claude/projects/<workspace key>/memory    Claude Code's memory for the workspace
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
WS=${LATTICE_WS:-$(dirname "$HERE")}
DATA=${LATTICE_DATA:-$HOME/data/lattice-train}
SKIP_SRL=0 SKIP_RUNTIME=0 SKIP_BUILD=0
for a in "$@"; do
  case $a in
    --skip-srl) SKIP_SRL=1 ;;
    --skip-runtime) SKIP_RUNTIME=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
say () { printf '\n== %s\n' "$*"; }

say "prerequisites"
missing=""
for t in git gh cargo rustup uv node npm python3 curl unzip rsync; do command -v $t >/dev/null || missing="$missing $t"; done
if [ -n "$missing" ]; then
  echo "missing:$missing"
  echo "install: xcode-select --install; Homebrew (https://brew.sh); brew install gh uv node;"
  echo "         rustup: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh; then gh auth login --git-protocol https"
  exit 1
fi
gh auth status >/dev/null 2>&1 || { echo "run: gh auth login --git-protocol https"; exit 1; }
gh auth setup-git   # git over HTTPS with gh's token (no SSH key needed)
command -v claude >/dev/null || echo "note: Claude Code isn't installed (npm i -g @anthropic-ai/claude-code); MCP registration is skipped"
rustup target add wasm32-unknown-unknown >/dev/null   # Lattice's CI checks the wasm build
[ "$HERE" = "$WS/gemma-e4b-lattice-finetune-" ] || echo "note: this repo is at $HERE; the workspace expects $WS/gemma-e4b-lattice-finetune-"

say "lattice repo"
if [ -d "$WS/lattice/.git" ]; then
  echo "present: $WS/lattice ($(git -C "$WS/lattice" branch --show-current))"
else
  git clone --branch feat/in-app-assistant https://github.com/shaansundar/lattice.git "$WS/lattice"
fi

say "workspace root files (.claude, .mcp.json, .gitignore, .ignore)"
rsync -a --ignore-existing "$HERE/workspace/root/" "$WS/"
ls -A "$WS"

say "Claude Code memory"
KEY=$(printf '%s' "$WS" | sed 's/[^A-Za-z0-9]/-/g')
MEM="$HOME/.claude/projects/$KEY/memory"
mkdir -p "$MEM"
rsync -a --update "$HERE/workspace/claude-memory/" "$MEM/"   # never replaces a newer local file
echo "$MEM: $(ls "$MEM" | tr '\n' ' ')"

say "tools: graft, colab-mcp"
command -v graft >/dev/null || npm i -g @nanonets/graft
command -v colab-mcp >/dev/null || [ -x "$HOME/.local/bin/colab-mcp" ] || uv tool install git+https://github.com/googlecolab/colab-mcp
if command -v claude >/dev/null; then
  claude mcp get colab-mcp >/dev/null 2>&1 || claude mcp add -s user colab-mcp "$HOME/.local/bin/colab-mcp"
fi

say "generated training data -> $DATA/out"
if [ -s "$DATA/out/lattice_mix.jsonl" ]; then echo present; else
  mkdir -p "$DATA" && tar -C "$DATA" -xJf "$HERE/data/lattice/snapshot/lattice-train-out.tar.xz" && ls "$DATA/out"
fi

say "Spreadsheet-RL workbooks -> $DATA/srl (ExcelForum generator + evals; ~1 GB)"
if [ $SKIP_SRL = 1 ]; then echo skipped
elif [ -d "$DATA/srl/excelforum" ]; then echo present
else
  mkdir -p "$DATA/srl" && cd "$DATA/srl"
  curl -fL -o spreadsheets.zip https://huggingface.co/datasets/Spreadsheet-RL/Spreadsheet-RL/resolve/main/spreadsheets.zip
  unzip -q spreadsheets.zip 'excelforum/*' 'spreadsheetbench/*' 'spreadsheetbench_verified/*' && rm spreadsheets.zip
  cd "$HERE"
fi

say "runtimes -> $DATA/runtime (llama.cpp b11555 release, mistral.rs v0.9.4 CPU build)"
if [ $SKIP_RUNTIME = 1 ]; then echo skipped; else
  L="$DATA/runtime/llama-b11555"
  if [ -x "$L/llama-b11555/llama-server" ]; then echo "llama.cpp present"; else
    mkdir -p "$L" && cd "$L"
    curl -fLO https://github.com/ggml-org/llama.cpp/releases/download/b11555/llama-b11555-bin-macos-arm64.tar.gz
    tar -xzf llama-b11555-bin-macos-arm64.tar.gz   # unpacks to llama-b11555/
    cd "$HERE"
  fi
  R="$DATA/runtime/mistralrs"
  if [ -x "$R/install/bin/mistralrs" ]; then echo "mistral.rs present"; else
    mkdir -p "$R"
    CARGO_TARGET_DIR="$R/target" cargo install --git https://github.com/EricLBuehler/mistral.rs --tag v0.9.4 mistralrs-cli \
      --root "$R/install" 2>&1 | tee "$R/build.log" | tail -3
  fi
fi

say "build lattice-cli (data generators, evals) and the assistant's ask example (runtime benchmark)"
if [ $SKIP_BUILD = 1 ]; then echo skipped; else
  (cd "$WS/lattice" && cargo build --release -p lattice-cli && cargo build --release -p lattice-assistant --example ask)
fi

say "models (download by hand from Google Drive: My Drive/gemma-e4b-lattice/gguf/)"
mkdir -p "$DATA/gguf"
for m in lattice-e4b-Q4_K_M.gguf lattice-e2b-Q4_K_M.gguf; do
  if [ -s "$DATA/gguf/$m" ]; then echo "present: $m"; else echo "MISSING: $DATA/gguf/$m"; fi
done

say "status"
for f in "$WS/lattice/target/release/lattice-cli" "$WS/lattice/target/release/examples/ask" "$DATA/out/lattice_mix.jsonl" \
  "$DATA/srl/excelforum" "$DATA/runtime/llama-b11555/llama-b11555/llama-server" "$DATA/runtime/mistralrs/install/bin/mistralrs" \
  "$DATA/gguf/lattice-e4b-Q4_K_M.gguf" "$DATA/gguf/lattice-e2b-Q4_K_M.gguf" "$MEM/MEMORY.md" "$WS/.claude/settings.json"; do
  if [ -e "$f" ]; then echo "  ok       $f"; else echo "  MISSING  $f"; fi
done
echo "Next: open Claude Code in $WS and say \"continue from the handoff in gemma-e4b-lattice-finetune-/README.md\"."
