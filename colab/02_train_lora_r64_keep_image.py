"""
02_train_lora_r64_keep_image — LoRA r=64, keep vision, drop audio, quota-safe.
Assistant-only loss: prompt tokens (system + user) are masked to -100; only the answer is learned.
Before training, a VRAM probe runs one forward/backward at the full --batch x --seq so OOM shows up in seconds.

Usage:
  python 02_train_lora_r64_keep_image.py --data /content/data/sft_mix.jsonl --out /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64 --epochs 1
Resume:
  --resume /content/drive/MyDrive/gemma-e4b-lattice/ckpts/full-r64/checkpoint-500
L4 fallback: --batch 1 --accum 16 --seq 1536
"""
import argparse, inspect, torch
from datasets import load_dataset
import transformers
from transformers import AutoProcessor, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

MODEL_ID = "google/gemma-4-E4B-it"


def render(proc, msgs, **kw):
    try:
        return proc.apply_chat_template(msgs, tokenize=False, enable_thinking=False, **kw)
    except TypeError:
        return proc.apply_chat_template(msgs, tokenize=False, **kw)


def build_features(proc, seq):
    tok = proc.tokenizer
    stats = {"prompt_mismatch": 0}

    def fn(ex):
        msgs = ex["messages"]
        full = render(proc, msgs)
        answer = msgs[-1]["content"].strip()
        cut = full.rfind(answer)
        prompt, completion = full[:cut], full[cut:]
        if prompt != render(proc, msgs[:-1], add_generation_prompt=True):
            stats["prompt_mismatch"] += 1
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion, add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[:seq]
        mask = ([0] * len(p_ids) + [1] * len(c_ids))[:seq]
        return {"input_ids": ids, "completion_mask": mask, "fits": len(p_ids) + len(c_ids) <= seq}
    return fn, stats


class CompletionCollator:
    def __init__(self, pad_id, with_token_types):
        self.pad_id, self.with_token_types = pad_id, with_token_types

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            x = torch.tensor(b["input_ids"]); m = torch.tensor(b["completion_mask"], dtype=torch.bool)
            ids[i, :len(x)] = x; att[i, :len(x)] = 1
            labels[i, :len(x)] = torch.where(m, x, torch.tensor(-100))
        out = {"input_ids": ids, "attention_mask": att, "labels": labels}
        if self.with_token_types:
            out["token_type_ids"] = torch.zeros_like(ids)  # all text, no image tokens
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)  # 4 OOMs: fp32 logits over 262k vocab
    ap.add_argument("--resume", default=None)
    ap.add_argument("--logging-steps", type=int, default=25)
    ap.add_argument("--save-steps", type=int, default=100)
    a = ap.parse_args()

    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    # Class name differs across transformers versions; flash-attn may not be installed
    auto_cls = next(getattr(transformers, c) for c in
                    ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")
                    if hasattr(transformers, c))
    try:
        import flash_attn  # noqa: F401
        attn = "flash_attention_2"
    except ImportError:
        attn = "sdpa"
    print("Model class:", auto_cls.__name__, "attn:", attn)
    model = auto_cls.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto",
        attn_implementation=attn, trust_remote_code=True,
    )
    # Save VRAM: grad checkpointing, freeze vision encoder, train projector + LLM LoRA
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    for n, p in model.named_parameters():
        if "vision" in n.lower() and "projector" not in n.lower() and "mm_projector" not in n.lower():
            p.requires_grad = False
    with_token_types = "token_type_ids" in inspect.signature(model.forward).parameters

    lora = LoraConfig(
        r=64, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        # LLM only: keep LoRA off the vision/audio towers
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=a.data, split="train")
    fn, stats = build_features(proc, a.seq)
    ds = ds.map(fn, remove_columns=ds.column_names)
    n_all = len(ds)
    ds = ds.filter(lambda r: r["fits"]).remove_columns(["fits"])
    print(f"rows: {len(ds)} kept / {n_all - len(ds)} dropped (> {a.seq} tokens); "
          f"chat-template prompt mismatches: {stats['prompt_mismatch']}")
    lengths = sorted(len(r) for r in ds["input_ids"])
    supervised = sum(sum(m) for m in ds["completion_mask"]) / sum(lengths)
    print(f"tokens: median {lengths[len(lengths) // 2]} p95 {lengths[int(.95 * len(lengths))]} max {lengths[-1]}; "
          f"supervised (answer) share {supervised:.1%}")

    collator = CompletionCollator(proc.tokenizer.pad_token_id, with_token_types)

    # VRAM probe: worst case batch of full-length rows
    probe = collator([{"input_ids": [proc.tokenizer.bos_token_id] + [1000] * (a.seq - 1),
                       "completion_mask": [1] * a.seq}] * a.batch)
    model.train()
    loss = model(**{k: v.to(model.device) for k, v in probe.items()}).loss
    loss.backward()
    model.zero_grad(set_to_none=True)
    print(f"VRAM probe batch={a.batch} seq={a.seq}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
          f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        learning_rate=1.5e-4, lr_scheduler_type="cosine", warmup_steps=0.03,  # <1 = ratio (transformers 5)
        logging_steps=a.logging_steps, save_steps=a.save_steps, save_total_limit=3,
        bf16=True, gradient_checkpointing=True, optim="paged_adamw_8bit",
        train_sampling_strategy="group_by_length", remove_unused_columns=False, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(a.out)
    print(f"peak VRAM during training: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print("SAVED LoRA to", a.out)


if __name__ == "__main__":
    main()
