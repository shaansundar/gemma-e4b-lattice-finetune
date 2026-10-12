"""
04_export_gguf — merge LoRA -> bf16 -> GGUF Q4_K_M + mmproj.
Run after eval passes. Requires merged safetensors + llama.cpp convert script.

Usage:
  python 04_export_gguf.py --adapter /content/drive/MyDrive/gemma-e4b-lattice/ckpts --out /content/drive/MyDrive/gemma-e4b-lattice/export
Steps:
  1. Merge adapter into base via PEFT (needs A100/L4 RAM).
  2. Save merged to $OUT/merged-bf16.
  3. Convert with llama.cpp convert_hf_to_gguf.py (text + mmproj separately for vision).
     If convert fails (Gemma-4 too new), fallback: ship merged safetensors + 4-bit transformers bundle.
"""
import argparse, os, torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from peft import PeftModel

MODEL_ID = "google/gemma-4-E4B-it"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("Loading base + adapter...")
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    base = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, a.adapter)
    merged = model.merge_and_unload()
    mp = os.path.join(a.out, "merged-bf16")
    merged.save_pretrained(mp)
    proc.save_pretrained(mp)
    print("Merged saved to", mp)
    print("Next (shell):")
    print("  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp")
    print(f"  python convert_hf_to_gguf.py {mp} --outfile {a.out}/gemma-e4b-lattice-q8_0.gguf --outtype q8_0")
    print(f"  ./llama-quantize {a.out}/gemma-e4b-lattice-q8_0.gguf {a.out}/gemma-e4b-lattice-q4_k_m.gguf Q4_K_M")
    print("  # vision: convert mmproj separately if script supports gemma4; else transformers fallback")
    print("If convert_hf_to_gguf lacks gemma4: STOP, ship merged-bf16 + bitsandbytes 4-bit instead (see offline-app/README.md).")

if __name__ == "__main__":
    main()
