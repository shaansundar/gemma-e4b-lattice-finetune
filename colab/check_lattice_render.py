"""
Pre-training check: Lattice rows render with Gemma's chat template WITHOUT native tool declarations (the tool list lives
in the system prompt), tool calls/responses appear in the text, and every assistant turn gets a supervision span.
Exits non-zero (the chain stops) if any sampled row fails.
"""
import json, random, sys

sys.path.insert(0, "/content/repo")
from transformers import AutoTokenizer
from evalkit.chat import supervised_spans

rows = [json.loads(l) for l in open("/content/ldata/lattice_mix.jsonl")]
random.Random(0).shuffle(rows)
tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")
bad = 0
for r in rows[:300]:
    text, spans = supervised_spans(tok, r["messages"], None, r.get("enable_thinking", False))
    n_assist = sum(1 for m in r["messages"] if m["role"] == "assistant")
    has_calls = any(m.get("tool_calls") for m in r["messages"])
    if spans is None or len(spans) != n_assist or (has_calls and "<|tool_call>call:" not in text) or (has_calls and "<|tool_response>" not in text):
        bad += 1
        if bad <= 3:
            print("BAD", r["source"], spans is None, n_assist, text[-400:])
print(f"render check: {300 - bad}/300 rows ok")
sample = next(r for r in rows if any(m.get("tool_calls") for m in r["messages"]))
text, spans = supervised_spans(tok, sample["messages"], None, False)
print("SAMPLE SPAN:", repr(text[spans[0][0]:spans[0][1]][:300]))
sys.exit(1 if bad else 0)
