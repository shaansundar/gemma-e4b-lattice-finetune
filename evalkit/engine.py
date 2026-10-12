"""
Generation backends. vLLM (separate venv, /content/venv-vllm) is the default; HF transformers is the fallback.
Prompts are rendered by the caller and tokenized here with add_special_tokens=False (the template already has <bos>).
Outputs keep special tokens so thinking channels and tool calls can be parsed.
"""
import os, sys, traceback

THINK_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)  # Gemma's recommended sampling


def run_and_exit(main):
    """Run a generation script's main() and leave without waiting for vLLM's engine-core shutdown, which can block
    interpreter exit after the work is done (vLLM 0.31: the 2026-10-11 math replay sat 40 min past its last line with
    the A100 idle). Outputs must be written with `with` blocks inside main(). Child processes (the engine core) are
    killed so the GPU memory is free for the next step of a chain."""
    code = 0
    try:
        main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        import psutil
        for c in psutil.Process().children(recursive=True):
            c.kill()
    except Exception:
        pass
    os._exit(code)


class VLLMEngine:
    def __init__(self, model, max_model_len=20480, gpu_memory_utilization=None, seed=0):
        from vllm import LLM
        if gpu_memory_utilization is None:  # VLLM_GPU_UTIL lets an eval share the GPU with a training run
            gpu_memory_utilization = float(os.environ.get("VLLM_GPU_UTIL", "0.88"))
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.max_model_len = max_model_len
        kw = dict(model=model, tokenizer=model, dtype="bfloat16", max_model_len=max_model_len,
                  gpu_memory_utilization=gpu_memory_utilization, seed=seed, enable_prefix_caching=True)
        try:
            self.llm = LLM(limit_mm_per_prompt={"image": 0, "audio": 0}, **kw)
        except Exception as e:  # some versions reject the mm limits for this arch
            print("vLLM: retrying without limit_mm_per_prompt:", str(e)[:200], flush=True)
            self.llm = LLM(**kw)

    def generate(self, texts, max_tokens, temperature=0.0, top_p=1.0, top_k=-1, n=1, stop=None, seed=0):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ids = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        keep = [i for i, x in enumerate(ids) if len(x) + 16 < self.max_model_len]
        sp = []
        for i in keep:
            budget = min(max_tokens, self.max_model_len - len(ids[i]) - 1)
            sp.append(SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=budget,
                                     stop=stop, skip_special_tokens=False, seed=seed + i))
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in keep], sp, use_tqdm=False) if keep else []
        res = [[{"text": "", "finish": "prompt_too_long", "n_tokens": 0}] * n for _ in texts]
        for i, o in zip(keep, outs):
            res[i] = [{"text": c.text, "finish": c.finish_reason, "n_tokens": len(c.token_ids)} for c in o.outputs]
        return res


class HFEngine:
    """Fallback: batched transformers generate (slow, but no extra dependencies)."""

    def __init__(self, model, bs=16):
        import torch, transformers
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        cls = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForCausalLM)
        self.model = cls.from_pretrained(model, dtype=torch.bfloat16, device_map="auto").eval()
        self.bs = bs

    def generate(self, texts, max_tokens, temperature=0.0, top_p=1.0, top_k=-1, n=1, stop=None, seed=0):
        import torch
        torch.manual_seed(seed)
        flat = [(i, t) for i, t in enumerate(texts) for _ in range(n)]
        order = sorted(range(len(flat)), key=lambda k: len(flat[k][1]))
        res = [[] for _ in texts]
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([flat[k][1] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            kw = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
            if temperature > 0:
                kw.update(temperature=temperature, top_p=top_p, top_k=top_k if top_k > 0 else None)
            if stop:
                kw.update(stop_strings=stop, tokenizer=self.tok)
            with torch.no_grad():
                gen = self.model.generate(**enc, **kw)
            for j, k in enumerate(idx):
                toks = gen[j][enc["input_ids"].shape[1]:]
                text = self.tok.decode(toks, skip_special_tokens=False)
                for s_ in stop or []:
                    if s_ in text:
                        text = text.split(s_)[0]
                res[flat[k][0]].append({"text": text, "finish": "length" if len(toks) >= max_tokens else "stop", "n_tokens": len(toks)})
        return res


def make_engine(model, backend="vllm", **kw):
    if backend == "vllm":
        try:
            return VLLMEngine(model, **kw)
        except ImportError as e:
            print("vLLM unavailable, falling back to HF:", e, flush=True)
    return HFEngine(model)
