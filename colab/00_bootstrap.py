"""
00_bootstrap — paste as Cell 0 in
https://colab.research.google.com/drive/1Ag3mWMrwXGULWqA_wNum_TTjSb7TIjdM?usp=sharing
Runtime -> Change runtime -> A100 + High-RAM. You run this cell in browser.

Checks GPU, installs deps, verifies Gemma-4-E4B-it processor.
Quota: ~2 min, negligible CU.
"""
import subprocess, sys

def sh(cmd):
    print("+", cmd)
    subprocess.run(cmd, shell=True, check=False)

# GPU check
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip install -U transformers accelerate peft trl bitsandbytes datasets huggingface_hub openpyxl pandas pillow sentencepiece protobuf")

from transformers import AutoProcessor
MODEL_ID = "google/gemma-4-E4B-it"
print("Loading processor:", MODEL_ID)
proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
print("Processor OK:", type(proc).__name__)

# Chat template smoke test: image BEFORE text, thinking off for smoke
msgs = [
    {"role": "system", "content": "You are a spreadsheet expert."},
    {"role": "user", "content": "Write =SUM(B2:B9) explanation in one line."},
]
try:
    out = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print(out[:800])
except TypeError:
    out = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print(out[:800])
print("BOOTSTRAP OK. Next: 01_dataset.py")
