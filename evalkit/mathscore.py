"""
Math answer checking. MATH-500 uses HF math-verify (parse + verify, as in the Qwen/OpenR1 evals) on the final
answer text (thinking already stripped); a string-normalised check is kept as a logged secondary.
GSM8K compares numbers and records which extraction rule fired.
"""
import re

try:
    from math_verify import parse as mv_parse, verify as mv_verify
    HAVE_MATH_VERIFY = True
except Exception:  # pragma: no cover - scorer falls back to string normalisation
    HAVE_MATH_VERIFY = False

MATH_PROMPT = "{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
    return None


def norm_tex(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("dfrac", "frac"), ("tfrac", "frac"),
                 ("^\\circ", ""), ("^{\\circ}", ""), ("\\$", ""), ("$", ""), (" ", ""), ("\\%", ""), ("%", "")]:
        s = s.replace(a, b)
    s = s.rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(round(f, 6))
    except ValueError:
        return s


def math_equal(final_text, gold):
    """-> dict(ok, strict_boxed_ok, pred). `final_text` is the answer channel only."""
    boxed = last_boxed(final_text or "")
    strict = boxed is not None and norm_tex(boxed) == norm_tex(gold)
    ok = strict
    if HAVE_MATH_VERIFY and final_text:
        try:
            g = mv_parse("\\boxed{" + gold + "}")
            p = mv_parse(final_text)
            ok = bool(g) and bool(p) and bool(mv_verify(g, p))
        except Exception:
            ok = strict
    return {"ok": bool(ok or strict), "strict_boxed_ok": bool(strict), "pred": boxed}


def norm_num(x):
    x = x.replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(x)
        return f
    except ValueError:
        return None


_NUM = r"-?\$?\s*\d[\d,]*\.?\d*"


def extract_number(text):
    """-> (value or None, rule). Prefers boxed / 'Final answer' / '####' / 'answer is' before the last number."""
    s = (text or "").replace("**", "")
    boxed = last_boxed(s)
    if boxed is not None:
        m = re.findall(_NUM, boxed.replace("\\$", "$").replace("\\!", ""))
        if m:
            return norm_num(m[-1].replace(" ", "")), "boxed"
    for rule, pat in (("final_answer", r"Final answer:?\s*(" + _NUM + ")"), ("hashes", r"####\s*(" + _NUM + ")"),
                      ("answer_is", r"answer is:?\s*(" + _NUM + ")")):
        m = re.findall(pat, s, re.I)
        if m:
            return norm_num(m[-1].replace(" ", "")), rule
    m = re.findall(_NUM, s)
    return (norm_num(m[-1].replace(" ", "")), "last_number") if m else (None, "none")


def gsm8k_gold(answer):
    return norm_num(answer.split("####")[-1].strip())


def numbers_equal(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))
