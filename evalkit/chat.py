"""
Gemma-4 chat helpers: rendering with per-assistant-turn supervision spans, thinking-channel splitting,
and parsing/formatting of Gemma's native tool calls (`<|tool_call>call:NAME{k:v}<tool_call|>`).

Template facts this relies on (google/gemma-4-E4B-it chat_template.jinja, 2026-07-09):
- enable_thinking puts `<|think|>` at the top of the system turn; an assistant `reasoning_content` after the last
  user turn renders as `<|channel>thought\n...\n<channel|>` before the answer.
- an assistant message with tool_calls and no responses yet ends with `<|tool_response>` (the model's stop signal);
  following role=tool messages render as `<|tool_response>response:NAME{value:...}<tool_response|>` in the same turn.
- assistant text is rendered *after* its tool calls/responses, so tool-calling turns must carry empty content.
"""
import re

Q = '<|"|>'
SPECIAL_STRIP = ["<eos>", "<turn|>", "<end_of_turn>", "<|tool_response>", "<bos>"]


def render(tok, messages, tools=None, enable_thinking=False, add_generation_prompt=False):
    kw = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    if tools:
        kw["tools"] = tools
    try:
        return tok.apply_chat_template(messages, enable_thinking=enable_thinking, **kw)
    except TypeError:
        return tok.apply_chat_template(messages, **kw)


def supervised_spans(tok, messages, tools=None, enable_thinking=False):
    """Full rendered text + [(start, end)] char spans of every assistant turn (what the model must generate).
    Returns (text, None) if the template breaks the prefix property for this conversation."""
    full = render(tok, messages, tools, enable_thinking)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt_i = render(tok, messages[:i], tools, enable_thinking, add_generation_prompt=True)
        full_i = render(tok, messages[:i + 1], tools, enable_thinking)
        if not (full_i.startswith(prompt_i) and full.startswith(full_i)):
            return full, None
        spans.append((len(prompt_i), len(full_i)))
    return full, spans


def tokenize_with_mask(tok, text, spans, max_len=None):
    """Token ids + 0/1 mask (1 = supervised) from char spans; uses offsets when the tokenizer is fast."""
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        mask = [1 if any(a <= s < b for a, b in spans) else 0 for s, _ in offs]
    except (NotImplementedError, TypeError, KeyError):
        ids, mask, pos = [], [], 0
        cuts = sorted({0, len(text), *[x for sp in spans for x in sp]})
        for a, b in zip(cuts, cuts[1:]):
            piece = tok(text[a:b], add_special_tokens=False)["input_ids"]
            sup = any(sa <= a < sb for sa, sb in spans)
            ids += piece
            mask += [1 if sup else 0] * len(piece)
    if max_len is not None:
        ids, mask = ids[:max_len], mask[:max_len]
    return ids, mask


def split_thinking(text):
    """-> (thought, final, closed). closed=False when a thinking channel was opened but never closed (truncated)."""
    t = text
    if "<|channel>" in t or "<channel|>" in t:
        if "<channel|>" in t:
            head, final = t.rsplit("<channel|>", 1)
            thought = head.split("<|channel>", 1)[-1]
            if thought.startswith("thought"):
                thought = thought[len("thought"):]
            return thought.strip(), clean_final(final), True
        thought = t.split("<|channel>", 1)[-1]
        if thought.startswith("thought"):
            thought = thought[len("thought"):]
        return thought.strip(), "", False
    return "", clean_final(t), True


def clean_final(t):
    for s in SPECIAL_STRIP:
        t = t.replace(s, "")
    return t.strip()


# ---------------- tool calls ----------------

_CALL_RE = re.compile(r"<\|tool_call>\s*call:\s*([A-Za-z_][\w\-.]*)\s*\{")


def _skip_ws(s, i):
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def _parse_value(s, i):
    i = _skip_ws(s, i)
    if s.startswith(Q, i):
        j = s.find(Q, i + len(Q))
        if j < 0:
            raise ValueError("unterminated string")
        return s[i + len(Q):j], j + len(Q)
    if i < len(s) and s[i] == '"':
        j = i + 1
        buf = []
        while j < len(s) and s[j] != '"':
            if s[j] == "\\" and j + 1 < len(s):
                buf.append({"n": "\n", "t": "\t"}.get(s[j + 1], s[j + 1]))
                j += 2
                continue
            buf.append(s[j])
            j += 1
        return "".join(buf), j + 1
    if i < len(s) and s[i] == "{":
        return _parse_object(s, i + 1)
    if i < len(s) and s[i] == "[":
        out, i = [], i + 1
        while True:
            i = _skip_ws(s, i)
            if i >= len(s):
                raise ValueError("unterminated list")
            if s[i] == "]":
                return out, i + 1
            v, i = _parse_value(s, i)
            out.append(v)
            i = _skip_ws(s, i)
            if i < len(s) and s[i] == ",":
                i += 1
            elif i < len(s) and s[i] != "]":
                raise ValueError(f"unexpected {s[i]!r} in list")
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    if j == i:  # no progress: malformed (never loop forever on bad model output)
        raise ValueError("empty value")
    raw = s[i:j].strip()
    lit = {"true": True, "false": False, "null": None}
    if raw in lit:
        return lit[raw], j
    try:
        return (int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)), j
    except ValueError:
        return raw, j


def _parse_object(s, i):
    out = {}
    while True:
        i = _skip_ws(s, i)
        if i >= len(s):
            raise ValueError("unterminated object")
        if s[i] == "}":
            return out, i + 1
        if s.startswith(Q, i):
            j = s.find(Q, i + len(Q))
            key, i = s[i + len(Q):j], j + len(Q)
        elif s[i] == '"':
            j = s.find('"', i + 1)
            key, i = s[i + 1:j], j + 1
        else:
            j = s.find(":", i)
            if j < 0:
                raise ValueError("missing ':' in object")
            key, i = s[i:j].strip(), j
        i = _skip_ws(s, i)
        if i < len(s) and s[i] == ":":
            i += 1
        val, i = _parse_value(s, i)
        out[key] = val
        i = _skip_ws(s, i)
        if i < len(s) and s[i] == ",":
            i += 1
        elif i < len(s) and s[i] != "}":
            raise ValueError(f"unexpected {s[i]!r} in object")


def parse_tool_calls(text):
    """-> [{"name": str, "arguments": dict}] for every well-formed native tool call in the text."""
    calls = []
    for m in _CALL_RE.finditer(text):
        try:
            args, _ = _parse_object(text, m.end())
        except (ValueError, IndexError):
            continue
        calls.append({"name": m.group(1), "arguments": args})
    return calls


def assistant_tool_message(calls, idx_start=0):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{idx_start + k}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
        for k, c in enumerate(calls)]}


def tool_message(call_id, name, content):
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}
