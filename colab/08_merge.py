"""
08_merge — fold a LoRA adapter into Gemma-4-E4B-it and save a full bf16 checkpoint vLLM can load
(weights + processor/tokenizer + the base repo's chat template and generation config).

Usage: python colab/08_merge.py --adapter /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64 --out /content/models/v1-merged
"""
import argparse, os, shutil

import torch

MODEL_ID = "google/gemma-4-E4B-it"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default=MODEL_ID, help="e.g. google/gemma-4-E2B-it for the low-end tier")
    a = ap.parse_args()
    import transformers
    from transformers import AutoProcessor
    from peft import PeftModel
    from huggingface_hub import hf_hub_download
    cls = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(a.base_model, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, max_shard_size="4GB")
    AutoProcessor.from_pretrained(a.base_model).save_pretrained(a.out)
    for f in ["chat_template.jinja", "generation_config.json"]:
        try:
            shutil.copy(hf_hub_download(a.base_model, f), os.path.join(a.out, f))
        except Exception as e:
            print("note:", f, e)
    print("MERGED", a.adapter, "->", a.out, flush=True)


if __name__ == "__main__":
    main()
