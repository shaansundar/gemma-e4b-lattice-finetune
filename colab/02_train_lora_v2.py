"""
02_train_lora_v2 — LoRA r=64 on Gemma-4-E4B-it with a custom training loop.

- Rows: {"messages", "tools"?, "enable_thinking"?, "source"}. Each row is rendered with the chat template and the loss
  covers only assistant turns (evalkit.chat.supervised_spans): thinking traces (reasoning_content), final answers,
  tool calls (+ the `<|tool_response>` stop token) and every step of multi-turn agent trajectories. v1's
  `rfind(answer)` split would have masked thinking traces as prompt.
- Token-budget batching: rows sorted by length and packed into micro-batches of <= --tokens-per-mb padded tokens.
- Chunked cross-entropy: the LM head is applied in 1k-token chunks under activation checkpointing, so the 262k-vocab
  logits are never materialised for the whole batch (the v1 OOM cause). Checked against the model's own loss first.
- 8-bit paged AdamW on LoRA params, warmup + cosine, grad-clip 1.0, checkpoints (adapter + optimizer) every
  --save-every steps to Drive with --resume support.

Usage:
  python colab/02_train_lora_v2.py --data /content/v2/data/sft_mix_v2.jsonl --out /content/drive/MyDrive/gemma-e4b-lattice/ckpts/v2-r64
"""
import argparse, json, math, os, random, sys, time
from collections import Counter

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.chat import supervised_spans, tokenize_with_mask

MODEL_ID = "google/gemma-4-E4B-it"


class CaptureHead(torch.nn.Module):
    """Stands in for lm_head: records the final hidden states and returns a 1-wide dummy logit tensor."""

    def __init__(self):
        super().__init__()
        self.h = None

    def forward(self, x):
        self.h = x
        return x[..., :1]


def _ce_chunk(h, w, y, cap):
    logits = F.linear(h, w).float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return F.cross_entropy(logits, y, reduction="sum")


def chunked_ce_sum(hidden, ids, mask, weight, cap, chunk=1024):
    """Sum of next-token CE over supervised positions (mask on the *target* token)."""
    h = hidden[:, :-1][mask[:, 1:]]
    y = ids[:, 1:][mask[:, 1:]]
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + torch.utils.checkpoint.checkpoint(_ce_chunk, h[i:i + chunk], weight, y[i:i + chunk], cap,
                                                          use_reentrant=False)
    return total, y.shape[0]


def encode_rows(tok, rows, max_len):
    out, drops = [], Counter()
    for r in rows:
        text, spans = supervised_spans(tok, r["messages"], r.get("tools"), r.get("enable_thinking", False))
        src = r.get("source", "?").split("/")[0]
        if spans is None:
            drops[f"{src}:template"] += 1
            continue
        ids, mask = tokenize_with_mask(tok, text, spans)
        if len(ids) > max_len:
            drops[f"{src}:too_long"] += 1
            continue
        if sum(mask) == 0:
            drops[f"{src}:no_supervision"] += 1
            continue
        out.append({"ids": ids, "mask": mask, "source": src})
    return out, drops


def make_microbatches(examples, tokens_per_mb, seed):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["ids"]))
    mbs, cur, cur_max = [], [], 0
    for i in order:
        n = len(examples[i]["ids"])
        if cur and max(cur_max, n) * (len(cur) + 1) > tokens_per_mb:
            mbs.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        mbs.append(cur)
    random.Random(seed).shuffle(mbs)
    return mbs


def collate(examples, idx, pad_id, device):
    n = max(len(examples[i]["ids"]) for i in idx)
    ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    msk = torch.zeros((len(idx), n), dtype=torch.bool)
    for b, i in enumerate(idx):
        x = examples[i]
        L = len(x["ids"])
        ids[b, :L] = torch.tensor(x["ids"])
        att[b, :L] = 1
        msk[b, :L] = torch.tensor(x["mask"], dtype=torch.bool)
    return ids.to(device), att.to(device), msk.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--tokens-per-mb", type=int, default=16384)
    ap.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--init-adapter", default=None, help="start from an existing LoRA adapter (fresh optimizer/schedule)")
    ap.add_argument("--base-model", default=MODEL_ID, help="e.g. google/gemma-4-E2B-it for the low-end tier")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import transformers
    from transformers import AutoProcessor
    from peft import LoraConfig, get_peft_model, PeftModel
    import bitsandbytes as bnb

    torch.manual_seed(a.seed)
    dev = "cuda"
    proc = AutoProcessor.from_pretrained(a.base_model)
    tok = proc.tokenizer
    rows = [json.loads(l) for l in open(a.data)]
    t0 = time.time()
    examples, drops = encode_rows(tok, rows, a.max_len)
    n_tok = sum(len(e["ids"]) for e in examples)
    n_sup = sum(sum(e["mask"]) for e in examples)
    print(f"encoded {len(examples)}/{len(rows)} rows in {time.time() - t0:.0f}s; tokens {n_tok / 1e6:.2f}M, "
          f"supervised {n_sup / 1e6:.2f}M ({n_sup / n_tok:.1%}); drops {dict(drops)}", flush=True)
    print("rows by source:", dict(Counter(e["source"] for e in examples)), flush=True)

    cls = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    model = cls.from_pretrained(a.base_model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    import inspect
    with_tt = "token_type_ids" in inspect.signature(model.forward).parameters
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if a.resume or a.init_adapter:
        model = PeftModel.from_pretrained(model, a.resume or a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=a.rank, lora_alpha=a.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.print_trainable_parameters()
    base = model.get_base_model()
    head = base.lm_head
    W = head.weight
    cap = getattr(base.config.get_text_config(), "final_logit_softcapping", None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def fwd(ids, att):
        kw = {"input_ids": ids, "attention_mask": att}
        if with_tt:
            kw["token_type_ids"] = torch.zeros_like(ids)
        return model(**kw)

    # --- verify chunked CE against the model's own loss on a small batch ---
    probe = sorted(range(len(examples)), key=lambda i: len(examples[i]["ids"]))[len(examples) // 2: len(examples) // 2 + 2]
    ids, att, msk = collate(examples, probe, pad_id, dev)
    labels = torch.where(msk, ids, torch.full_like(ids, -100))
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kw = {"input_ids": ids, "attention_mask": att, "labels": labels}
        if with_tt:
            kw["token_type_ids"] = torch.zeros_like(ids)
        ref = model(**kw).loss.float().item()
        cap_head = CaptureHead()
        base.lm_head = cap_head
        fwd(ids, att)
        s, n = chunked_ce_sum(cap_head.h, ids, msk, W, cap)
        mine = (s / n).item()
    print(f"loss check: model {ref:.4f} vs chunked {mine:.4f} (softcap={cap})", flush=True)
    assert abs(ref - mine) < 0.02 * max(1.0, ref), "chunked CE disagrees with the model loss"
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    mbs = make_microbatches(examples, a.tokens_per_mb, a.seed)
    n_epochs = max(1, math.ceil(a.epochs))
    schedule = []
    for ep in range(n_epochs):
        mbs_ep = make_microbatches(examples, a.tokens_per_mb, a.seed + ep)
        if ep == n_epochs - 1 and a.epochs % 1:
            mbs_ep = mbs_ep[: int(len(mbs_ep) * (a.epochs % 1))]
        schedule += mbs_ep
    total_steps = math.ceil(len(schedule) / a.accum)
    warm = max(1, int(a.warmup * total_steps))
    lr_at = lambda s: a.lr * (s + 1) / warm if s < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    start_step = 0
    if a.resume and os.path.exists(os.path.join(a.resume, "trainer_state.pt")):
        st = torch.load(os.path.join(a.resume, "trainer_state.pt"), weights_only=False)
        opt.load_state_dict(st["opt"])
        start_step = st["step"]
        print("resumed at step", start_step, flush=True)
    print(f"micro-batches {len(schedule)}, steps {total_steps}, warmup {warm}, tokens/mb <= {a.tokens_per_mb}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t_last, tok_seen, loss_acc, n_acc = time.time(), 0, 0.0, 0
    for step in range(start_step, total_steps):
        group = schedule[step * a.accum:(step + 1) * a.accum]
        n_step = sum(sum(sum(examples[i]["mask"][1:]) for i in mb) for mb in group)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        for mb in group:
            ids, att, msk = collate(examples, mb, pad_id, dev)
            cap_head = CaptureHead()
            base.lm_head = cap_head
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fwd(ids, att)
                s, n = chunked_ce_sum(cap_head.h, ids, msk, W, cap)
            (s / max(1, n_step)).backward()
            loss_acc += s.item()
            n_acc += n
            tok_seen += int(att.sum().item())
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % a.log_every == 0 or step == start_step:
            dt = time.time() - t_last
            rec = {"step": step + 1, "of": total_steps, "loss": round(loss_acc / max(1, n_acc), 4), "lr": lr_at(step),
                   "grad_norm": round(gn, 3), "tok_per_s": round(tok_seen / max(dt, 1e-6)),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_last, tok_seen, loss_acc, n_acc = time.time(), 0, 0.0, 0
        if (step + 1) % a.save_every == 0 or step + 1 == total_steps:
            ck = os.path.join(a.out, f"checkpoint-{step + 1}")
            base.lm_head = head
            model.save_pretrained(ck)
            torch.save({"opt": opt.state_dict(), "step": step + 1}, os.path.join(ck, "trainer_state.pt"))
            print("saved", ck, flush=True)
    base.lm_head = head
    model.save_pretrained(a.out)
    print("SAVED final adapter to", a.out, flush=True)


if __name__ == "__main__":
    main()
