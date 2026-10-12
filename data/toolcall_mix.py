"""
toolcall_mix — generic single-turn function-calling rows in Gemma-4's native tool format, to keep the tool-call
syntax robust for the spreadsheet agent. Source: lockon/xlam-function-calling-60k (CC-BY-4.0 mirror of
Salesforce/xlam-function-calling-60k, which is gated). Each row: tools + user query -> assistant tool_calls.

Usage: python data/toolcall_mix.py --n 800 --out /content/v2/data/toolcall.jsonl
"""
import argparse, json, random

TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number",
            "number": "number", "bool": "boolean", "boolean": "boolean", "list": "array", "dict": "object"}


def to_schema(tool):
    props, req = {}, []
    for name, p in (tool.get("parameters") or {}).items():
        t = str(p.get("type", "string")).split(",")[0].strip()
        base = t.split("[")[0].lower().replace("list", "list")
        jt = TYPE_MAP.get(base, "array" if base.startswith(("list", "tuple")) else "string")
        prop = {"type": jt, "description": str(p.get("description", ""))[:300]}
        if jt == "array":
            prop["items"] = {"type": "string"}
        props[name] = prop
        if "default" not in p and "optional" not in t.lower():
            req.append(name)
    return {"type": "function", "function": {"name": tool["name"], "description": str(tool.get("description", ""))[:500],
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("lockon/xlam-function-calling-60k", split="train").shuffle(seed=0)
    rows = []
    for r in ds:
        if len(rows) >= a.n:
            break
        try:
            tools = [to_schema(t) for t in json.loads(r["tools"])]
            calls = json.loads(r["answers"])
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if not calls or len(tools) > 6 or len(calls) > 3 or any(not isinstance(c.get("arguments"), dict) for c in calls):
            continue
        rows.append({"messages": [{"role": "user", "content": r["query"]},
                                  {"role": "assistant", "content": "", "tool_calls": [
                                      {"id": f"call_{k}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                      for k, c in enumerate(calls)]}],
                     "tools": tools, "enable_thinking": False, "source": "toolcall_xlam"})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(rows), "rows")


if __name__ == "__main__":
    main()
