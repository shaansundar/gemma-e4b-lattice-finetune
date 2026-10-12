# Colab setup for the Lattice-assistant round (fresh A100 runtime). Log: /content/lattice_setup.log
# Expects /content/repo (this repo) and /content/lattice (Lattice source) from the uploaded bundle.
set -x
pip install -q uv
uv venv /content/venv-vllm --python 3.12 --seed
uv pip install --python /content/venv-vllm/bin/python vllm==0.31.0 openpyxl datasets math-verify pandas pyarrow ninja
/content/venv-vllm/bin/python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
/usr/bin/python3 -m pip install -q transformers==5.19.0 peft==0.21.2 accelerate openpyxl bitsandbytes matplotlib gguf sentencepiece
/usr/bin/python3 -m pip uninstall -y -q torchao
/usr/bin/python3 -c "import torch, transformers, peft; print('main', torch.__version__, transformers.__version__, peft.__version__)"
echo VENV_DONE   # the chain starts GPU replay here, while lattice-cli builds

# Linux lattice-cli (headless engine for data checks and evals)
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
. "$HOME/.cargo/env"
cd /content/lattice && cargo build --release -p lattice-cli && ./target/release/lattice-cli version

# ExcelForum dev tasks (eval only) + SpreadsheetBench instructions (decontamination)
mkdir -p /content/srl && cd /content/srl && wget -q https://huggingface.co/datasets/Spreadsheet-RL/Spreadsheet-RL/resolve/main/spreadsheets.zip \
  && unzip -q spreadsheets.zip 'excelforum/*' 'spreadsheetbench/*' 'spreadsheetbench_verified/*' && rm spreadsheets.zip
ls -d /content/srl/excelforum/*/* | wc -l

# llama.cpp: GGUF conversion + quantization for the app runtime
cd /content && git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd /content/llama.cpp && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF && cmake --build build --target llama-quantize -j 12
ls -la /content/llama.cpp/build/bin/llama-quantize
echo SETUP_DONE
