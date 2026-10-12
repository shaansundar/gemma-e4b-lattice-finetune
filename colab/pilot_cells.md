# Colab runbook — benchmark → train → benchmark (A100 + High-RAM, Drive mounted)
# Notebook: https://colab.research.google.com/drive/1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM?usp=sharing
# Scripts live in /content/repo (written by %%writefile cells; md5-checked against this repo).

## 0. Auth + deps (run the login cell yourself — Colab secrets only resolve from the UI)
```python
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"), add_to_git_credential=False)
```
```python
# deps; torchao removed because Colab's 0.10 breaks peft LoRA dispatch
!pip install -q -U transformers accelerate peft trl bitsandbytes datasets huggingface_hub openpyxl pandas && pip uninstall -y -q torchao
import os; from huggingface_hub import get_token; os.environ["HF_TOKEN"] = get_token()  # token visible to ! subprocesses
!apt-get -qq install -y libreoffice-calc-nogui   # headless recalc for scoring
!mkdir -p /content/srl && cd /content/srl && wget -q https://huggingface.co/datasets/Spreadsheet-RL/Spreadsheet-RL/resolve/main/spreadsheets.zip && unzip -q spreadsheets.zip 'excelforum/*' 'spreadsheetbench_verified/*'
```

## 1. Data + harness self-check
```
!python data/build_srl.py --root /content/srl --train-out /content/data/srl_train.jsonl --bench-out /content/data/bench_srl_raw.jsonl
!python data/excel_tasks.py --split train --out /content/data/excel_train.jsonl
!python data/excel_tasks.py --split bench --out /content/data/bench_excel.jsonl
!python colab/05_benchmark.py --validate-srl     # must print "excel harness gold check: ALL PASS"
```

## 2. Benchmark base   (~15 min)
`!python colab/05_benchmark.py --label base`

## 3. Train   (assistant-only loss, batch 4 x accum 4, seq 2048; VRAM probe prints first)
```
!python colab/01_dataset.py --out /content/data/sft_mix_full.jsonl
!python colab/02_train_lora_r64_keep_image.py --data /content/data/sft_mix_full.jsonl --out /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64 --logging-steps 10
```
Resume after disconnect: add `--resume /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64/checkpoint-<N>`.
L4 fallback: `--batch 2 --accum 8 --seq 1536`.

## 4. Benchmark finetuned + compare
```
!python colab/05_benchmark.py --label ft --adapter /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64
!python colab/06_compare.py --base base --ft ft      # writes bench/comparison.md
```
