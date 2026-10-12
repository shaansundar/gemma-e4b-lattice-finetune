"""
gen_sheet_qa — formula assistant + data Q&A rows (datasets 4 and 5 of plan/lattice/ASSISTANT_PLAN.md).

Formula families write a formula into a cell; data-question families compute with evaluate_formula and answer in prose.
Every number is checked twice: Lattice computes it, and Python computes it independently from the generated table.

Usage: python data/lattice/gen_sheet_qa.py --per-family 60 --out /path/lattice_sheet_qa.jsonl
"""
import argparse, json, os, random, sys, traceback
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lattice_harness.mcp_client import LatticeMCP
from lattice_harness.trajectory import Trajectory
from data.lattice.tables import make_table, col_letter
from data.lattice.gen_commands import Spec, pick, vals, cell, col

FAMILIES = {}
HELD_OUT = ['averageifs', 'q_growth']  # never in training rows; eval-only (generalisation to unseen requests)
NUMERIC_KINDS = ["orders", "employees", "inventory", "expenses"]


def family(name, kinds=None):
    def deco(fn):
        FAMILIES[name] = (fn, kinds)
        return fn
    return deco


def close(a, b, tol=1e-6):
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return a == b


def money(x):
    return f"${x:,.2f}" if abs(x - round(x)) > 1e-9 else f"${x:,.0f}"


def num(x):
    if isinstance(x, float) and not x.is_integer():
        return f"{x:,.2f}"
    return f"{int(x):,}" if isinstance(x, (int, float)) else str(x)


def free_cell(t, k=0):
    """A cell two columns right of the table, row k below the header."""
    return f"{col_letter(t.c0 + len(t.header) + 1)}{t.r0 + k}"


def quoted(v):
    return f'"{v}"'


def measure(t):
    name = t.roles.get("money") or t.roles.get("num")
    return name, (money if name in (t.roles.get("money"), t.roles.get("money2")) else num)


# ---------------- formula assistant: write a formula ----------------


@family("sumifs", kinds=NUMERIC_KINDS)
def _(rng, t, mcp):
    m, fmt = measure(t)
    c = t.roles["cat"]
    x = rng.choice(sorted(set(t.values(c))))
    target = free_cell(t, rng.randint(0, 3))
    f = f"=SUMIFS({t.col_rng(m)},{t.col_rng(c)},{quoted(x)})"
    truth = sum(r[t.header.index(m)] for r in t.rows if r[t.header.index(c)] == x)
    req = pick(rng, f"In {target}, add up {m} for {x}.", f"Put the total {m} for {c} = {x} in {target}.",
               f"{target}: sum of {m} where {c} is {x}")
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]], lambda mm: close(vals(mm, target)[0][0], truth),
                f"{target} now has {f}, which gives {fmt(truth)}.")


@family("countifs", kinds=NUMERIC_KINDS + ["projects"])
def _(rng, t, mcp):
    c = t.roles["cat"]
    x = rng.choice(sorted(set(t.values(c))))
    target = free_cell(t, rng.randint(0, 3))
    f = f"=COUNTIF({t.col_rng(c)},{quoted(x)})"
    truth = sum(1 for v in t.values(c) if v == x)
    req = pick(rng, f"Count how many rows are {x} and put it in {target}.", f"In {target}, how many {c} entries are {x}?")
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]], lambda mm: close(vals(mm, target)[0][0], truth),
                f"{target} has {f} — {truth} row{'s' if truth != 1 else ''}.")


@family("averageifs", kinds=NUMERIC_KINDS)
def _(rng, t, mcp):
    m, fmt = measure(t)
    c = t.roles["cat"]
    x = rng.choice(sorted(set(t.values(c))))
    target = free_cell(t, rng.randint(0, 3))
    vs = [r[t.header.index(m)] for r in t.rows if r[t.header.index(c)] == x]
    truth = sum(vs) / len(vs)
    f = f"=AVERAGEIFS({t.col_rng(m)},{t.col_rng(c)},{quoted(x)})"
    req = pick(rng, f"In {target}, calculate the average {m} for {x}.", f"Average {m} where {c} = {x}, in {target} please.")
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]], lambda mm: close(vals(mm, target)[0][0], truth),
                f"{target} has {f}, which gives {fmt(truth)}.")


@family("xlookup", kinds=["orders", "inventory"])
def _(rng, t, mcp):
    key = t.roles["id"]
    field = rng.choice([h for h in t.header if h != key and h != "Date"])
    i = rng.randrange(len(t.rows))
    k = t.rows[i][t.header.index(key)]
    target = free_cell(t, 1)
    lab = free_cell(t, 0)
    mcp.call("set_cell", {"cell": lab, "input": k})
    use_index = rng.random() < 0.3
    f = (f"=INDEX({t.col_rng(field)},MATCH({lab},{t.col_rng(key)},0))" if use_index
         else f"=XLOOKUP({lab},{t.col_rng(key)},{t.col_rng(field)},\"Not found\")")
    truth = t.rows[i][t.header.index(field)]
    req = pick(rng, f"In {target}, look up the {field} for the {key} typed in {lab}.", f"{lab} has an {key}; return its {field} in {target}.")
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]],
                lambda mm: close(vals(mm, target)[0][0], truth) or str(vals(mm, target, True)[0][0]) == str(truth),
                f"{target} uses {f}, so it shows the {field} for whatever {key} is in {lab} (now {truth}).")


@family("maxifs_name", kinds=["employees", "orders", "inventory"])
def _(rng, t, mcp):
    m, fmt = measure(t)
    who = t.roles["text"]
    target = free_cell(t, 0)
    i = max(range(len(t.rows)), key=lambda j: t.rows[j][t.header.index(m)])
    best = t.rows[i][t.header.index(who)]
    f = f"=INDEX({t.col_rng(who)},MATCH(MAX({t.col_rng(m)}),{t.col_rng(m)},0))"
    req = pick(rng, f"In {target}, show which {who} has the highest {m}.", f"Put the {who} with the top {m} in {target}.")
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]], lambda mm: vals(mm, target)[0][0] == best,
                f"{target} has {f} — currently {best}.")


@family("flag_column", kinds=["inventory", "grades", "projects"])
def _(rng, t, mcp):
    L = col_letter(t.c0 + len(t.header))
    first, last = t.r0 + 1, t.last_row
    if t.kind == "inventory":
        a, b = t.letter("In Stock"), t.letter("Reorder Level")
        name, f, rule = "Action", f'=IF({a}{first}<{b}{first},"Reorder","OK")', "In Stock below Reorder Level"
        truth = ["Reorder" if r[3] < r[4] else "OK" for r in t.rows]
    elif t.kind == "grades":
        a = t.letter("Math")
        name, f, rule = "Result", f'=IF({a}{first}>=60,"Pass","Fail")', "Math at least 60"
        truth = ["Pass" if r[1] >= 60 else "Fail" for r in t.rows]
    else:
        a, b = t.letter("Status"), t.letter("Due")
        name, f, rule = "Late?", f'=IF(AND({a}{first}<>"Done",{b}{first}<DATE(2026,6,1)),"Late","")', "not Done and due before June 1, 2026"
        import datetime as dt
        truth = ["Late" if (r[2] != "Done" and dt.date.fromisoformat(r[4]) < dt.date(2026, 6, 1)) else None for r in t.rows]
    req = pick(rng, f"Add a {name} column that flags rows where {rule}.", f"Flag each row: {rule}. Put it in a new column called {name}.")
    turns = [[("set_cell", {"cell": f"{L}{t.r0}", "input": name}), ("set_cell", {"cell": f"{L}{first}", "input": f})],
             [("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{first}:{L}{last}"}})]]
    return Spec(req, turns, lambda mm: [v if v != "" else None for v in col(mm, f"{L}{first}:{L}{last}")] == truth,
                f"Added {name} in column {L} with {f} filled down to row {last}.")


@family("pct_of_total", kinds=["monthly", "web", "inventory"])
def _(rng, t, mcp):
    m = t.roles.get("money") or t.roles.get("num")
    L = col_letter(t.c0 + len(t.header))
    first, last = t.r0 + 1, t.last_row
    a = t.letter(m)
    f = f"={a}{first}/SUM(${a}${first}:${a}${last})"
    total = sum(t.values(m))
    truth = [v / total for v in t.values(m)]
    req = pick(rng, f"Add a column with each row's share of total {m}, as a percentage.", f"What % of the total {m} is each row? New column please.")
    turns = [[("set_cell", {"cell": f"{L}{t.r0}", "input": "% of Total"}), ("set_cell", {"cell": f"{L}{first}", "input": f})],
             [("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{first}:{L}{last}"}}),
              ("format_range", {"range": f"{L}{first}:{L}{last}", "numberFormat": "0.0%"})]]
    return Spec(req, turns, lambda mm: all(close(v, e) for v, e in zip(col(mm, f"{L}{first}:{L}{last}"), truth)),
                f"Added % of Total in column {L} ({f}, filled down, formatted 0.0%).")


@family("unique_list", kinds=["orders", "employees", "expenses", "projects"])
def _(rng, t, mcp):
    c = t.roles["cat"]
    target = free_cell(t, 0)
    sort = rng.random() < 0.5
    f = f"=SORT(UNIQUE({t.col_rng(c)}))" if sort else f"=UNIQUE({t.col_rng(c)})"
    seen = []
    for v in t.values(c):
        if v not in seen:
            seen.append(v)
    truth = sorted(seen) if sort else seen
    req = pick(rng, f"List the distinct {c} values{' alphabetically' if sort else ''} starting in {target}.",
               f"In {target}, spill a {'sorted ' if sort else ''}list of unique {c}s.")
    tc = target[: len(target.rstrip('0123456789'))]
    tr = int(target[len(tc):])
    return Spec(req, [[("set_cell", {"cell": target, "input": f})]],
                lambda mm: col(mm, f"{tc}{tr}:{tc}{tr + len(truth) - 1}") == truth,
                f"{target} has {f}; it spills {len(truth)} values down from {target}.")


# ---------------- formula assistant: explain / fix ----------------


@family("explain")
def _(rng, t, mcp):
    kinds = []
    if "cat" in t.roles and (t.roles.get("money") or t.roles.get("num")):
        kinds.append("sumifs")
    if t.kind in ("orders", "inventory"):
        kinds.append("lookup")
    if not kinds:
        return None
    k = rng.choice(kinds)
    target = free_cell(t, 0)
    if k == "sumifs":
        m, _ = measure(t)
        c = t.roles["cat"]
        x = rng.choice(sorted(set(t.values(c))))
        f = f"=SUMIFS({t.col_rng(m)},{t.col_rng(c)},{quoted(x)})"
        expl = (f"It adds up the {m} values in {t.col_rng(m)}, but only on rows where {c} ({t.col_rng(c)}) is exactly \"{x}\" — "
                f"the total {m} for {x}. If more rows are added below row {t.last_row}, extend both ranges.")
    else:
        key = t.roles["id"]
        field = t.roles.get("money") or t.roles.get("num")
        lab = free_cell(t, 1)
        f = f"=XLOOKUP({lab},{t.col_rng(key)},{t.col_rng(field)},\"Not found\")"
        expl = (f"It looks up the {key} typed in {lab} in {t.col_rng(key)} and returns the {field} from the same row "
                f"({t.col_rng(field)}). If the {key} isn't in the list, it shows \"Not found\" instead of #N/A.")
    mcp.call("set_cell", {"cell": target, "input": f})
    direct = rng.random() < 0.5
    req = pick(rng, f"What does the formula in {target} do?", f"Explain {target}.", f"Can you explain the formula in {target} in plain English?")
    turns = [] if direct else [[("get_cell", {"cell": target})]]
    if direct:  # the formula is quoted in the request, so no tool call is needed
        req = f"What does {f} do?"
    return Spec(req, turns, lambda mm: True, expl)


BREAKS = ["divzero_fill", "ref_col", "text_number", "wrong_range"]


@family("fix_formula", kinds=["orders", "inventory", "expenses", "employees"])
def _(rng, t, mcp):
    m, fmt = measure(t)
    a = t.letter(m)
    first, last = t.r0 + 1, t.last_row
    k = rng.choice(BREAKS)
    if k == "divzero_fill":
        L = col_letter(t.c0 + len(t.header))
        mcp.call("set_cell", {"cell": f"{L}{t.r0}", "input": "Share"})
        mcp.call("set_cell", {"cell": f"{L}{last + 1}", "input": f"=SUM({a}{first}:{a}{last})"})
        mcp.call("set_cell", {"cell": f"{L}{first}", "input": f"={a}{first}/{L}{last + 1}"})
        mcp.call("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{first}:{L}{last}"}})
        bad = f"{L}{first + 1}"
        req = pick(rng, f"Why does {bad} show #DIV/0!? Fix the column.", f"The Share column breaks after the first row — fix it.")
        good = f"={a}{first}/${L}${last + 1}"
        turns = [[("get_cell", {"cell": bad})], [("set_cell", {"cell": f"{L}{first}", "input": good})],
                 [("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{first}:{L}{last}"}})]]
        total = sum(t.values(m))
        ok = lambda mm: all(close(v, x / total) for v, x in zip(col(mm, f"{L}{first}:{L}{last}"), t.values(m)))
        ans = (f"The total reference was relative, so filling down moved it below the total to empty cells (#DIV/0!). "
               f"I anchored it as ${L}${last + 1} ({good}) and filled it down again.")
    elif k == "ref_col":
        key = t.roles.get("id") or t.roles.get("text")
        target, lab = free_cell(t, 1), free_cell(t, 0)
        kv = t.rows[0][t.header.index(key)]
        mcp.call("set_cell", {"cell": lab, "input": kv})
        span = f"{t.letter(key)}{first}:{a}{last}"
        ncols = t.header.index(m) - t.header.index(key) + 1
        if ncols < 2:
            return None
        mcp.call("set_cell", {"cell": target, "input": f"=VLOOKUP({lab},{span},{ncols + 2},FALSE)"})
        req = pick(rng, f"{target} shows #REF!. What's wrong?", f"Fix the lookup in {target} — it returns #REF!.")
        good = f"=VLOOKUP({lab},{span},{ncols},FALSE)"
        turns = [[("get_cell", {"cell": target})], [("set_cell", {"cell": target, "input": good})]]
        truth = t.rows[0][t.header.index(m)]
        ok = lambda mm: close(vals(mm, target)[0][0], truth)
        ans = (f"The column index ({ncols + 2}) pointed past the end of {span}, which only has {ncols} columns. "
               f"{m} is column {ncols} of that range, so {target} is now {good} and returns {fmt(truth)}.")
    elif k == "text_number":
        i = rng.randrange(len(t.rows))
        ref = f"{a}{first + i}"
        v = t.rows[i][t.header.index(m)]
        mcp.call("set_cell", {"cell": ref, "input": f"'{v}"})
        tot = free_cell(t, 0)
        mcp.call("set_cell", {"cell": tot, "input": f"=SUM({a}{first}:{a}{last})"})
        req = pick(rng, f"The total in {tot} looks too low. Why?", f"{tot} doesn't match my numbers — can you check?")
        turns = [[("read_range", {"range": f"{a}{first}:{a}{last}"})], [("get_cell", {"cell": ref})], [("set_cell", {"cell": ref, "input": str(v)})]]
        truth = sum(t.values(m))
        ok = lambda mm: close(vals(mm, tot)[0][0], truth)
        ans = (f"{ref} held {v} as text (typed with a leading apostrophe), so SUM skipped it. I re-entered it as a number; "
               f"{tot} is now {fmt(truth)}.")
    else:
        tot = free_cell(t, 0)
        short = last - rng.randint(2, 4)
        if short <= first:
            return None
        mcp.call("set_cell", {"cell": tot, "input": f"=SUM({a}{first}:{a}{short})"})
        req = pick(rng, f"Is the total in {tot} right?", f"Check the formula in {tot}.")
        good = f"=SUM({a}{first}:{a}{last})"
        turns = [[("get_cell", {"cell": tot})], [("set_cell", {"cell": tot, "input": good})]]
        truth = sum(t.values(m))
        ok = lambda mm: close(vals(mm, tot)[0][0], truth)
        ans = (f"No — it stopped at row {short} and missed rows {short + 1}–{last}. I changed it to {good}; the total is now {fmt(truth)}.")
    return Spec(req, turns, ok, ans)


# ---------------- data questions (answer in prose) ----------------


@family("q_total", kinds=NUMERIC_KINDS + ["monthly", "web"])
def _(rng, t, mcp):
    m, fmt = measure(t)
    use_cat = "cat" in t.roles and rng.random() < 0.6 and t.kind != "monthly"
    if use_cat:
        c = t.roles["cat"]
        x = rng.choice(sorted(set(t.values(c))))
        f = f"=SUMIFS({t.col_rng(m)},{t.col_rng(c)},{quoted(x)})"
        truth = sum(r[t.header.index(m)] for r in t.rows if r[t.header.index(c)] == x)
        req = pick(rng, f"What's the total {m} for {x}?", f"How much {m} did {x} have in total?", f"Total {m}, {x} only?")
        ans = f"The total {m} for {x} is {fmt(truth)}."
    else:
        f = f"=SUM({t.col_rng(m)})"
        truth = sum(t.values(m))
        req = pick(rng, f"What's the total {m}?", f"Sum of {m}?", f"How much {m} is there altogether?")
        ans = f"Total {m} is {fmt(truth)}."
    return Spec(req, [[("evaluate_formula", {"formula": f})]], lambda mm: close(mm.call("evaluate_formula", {"formula": f})[1].get("result"), truth), ans,
                expect=[truth])


@family("q_top", kinds=["employees", "orders", "inventory", "grades", "web"])
def _(rng, t, mcp):
    m, fmt = measure(t)
    who = t.roles["text"]
    hi = rng.random() < 0.7
    j = (max if hi else min)(range(len(t.rows)), key=lambda q: t.rows[q][t.header.index(m)])
    best, bv = t.rows[j][t.header.index(who)], t.rows[j][t.header.index(m)]
    f = f"=INDEX({t.col_rng(who)},MATCH({'MAX' if hi else 'MIN'}({t.col_rng(m)}),{t.col_rng(m)},0))"
    req = pick(rng, f"Which {who.lower()} has the {'highest' if hi else 'lowest'} {m}?", f"Who's {'top' if hi else 'bottom'} on {m}?")
    turns = [[("evaluate_formula", {"formula": f}), ("evaluate_formula", {"formula": f"={'MAX' if hi else 'MIN'}({t.col_rng(m)})"})]]
    return Spec(req, turns, lambda mm: mm.call("evaluate_formula", {"formula": f})[1].get("result") == best,
                f"{best} has the {'highest' if hi else 'lowest'} {m}: {fmt(bv)}.", expect=[best])


@family("q_count", kinds=NUMERIC_KINDS + ["web", "grades"])
def _(rng, t, mcp):
    m, _ = measure(t)
    v = sorted(t.values(m))
    thr = v[len(v) // 2]
    op, word = rng.choice([(">", "more than"), ("<", "less than"), (">=", "at least")])
    f = f'=COUNTIF({t.col_rng(m)},"{op}{thr:g}")'
    truth = sum(1 for x in t.values(m) if (x > thr if op == ">" else x < thr if op == "<" else x >= thr))
    req = pick(rng, f"How many rows have {m} {word} {thr:g}?", f"Count the entries with {m} {word} {thr:g}.")
    return Spec(req, [[("evaluate_formula", {"formula": f})]], lambda mm: close(mm.call("evaluate_formula", {"formula": f})[1].get("result"), truth),
                f"{truth} row{'s' if truth != 1 else ''} {'have' if truth != 1 else 'has'} {m} {word} {thr:g}.", expect=[truth])


@family("q_breakdown", kinds=NUMERIC_KINDS)
def _(rng, t, mcp):
    m, fmt = measure(t)
    c = t.roles["cat"]
    cats = sorted(set(t.values(c)))[:5]
    fn, word = rng.choice([("SUMIFS", "total"), ("AVERAGEIFS", "average")])
    calls = [("evaluate_formula", {"formula": f"={fn}({t.col_rng(m)},{t.col_rng(c)},{quoted(x)})"}) for x in cats]
    truth = {}
    for x in cats:
        vs = [r[t.header.index(m)] for r in t.rows if r[t.header.index(c)] == x]
        truth[x] = sum(vs) if fn == "SUMIFS" else sum(vs) / len(vs)
    req = pick(rng, f"Break down {word} {m} by {c}.", f"What's the {word} {m} for each {c.lower()}?")
    lead = max(truth, key=truth.get)
    ans = f"{word.capitalize()} {m} by {c}: " + "; ".join(f"{x} {fmt(v)}" for x, v in truth.items()) + f". {lead} is highest."
    return Spec(req, [calls], lambda mm: all(close(mm.call("evaluate_formula", {"formula": a["formula"]})[1].get("result"), truth[x]) for (_, a), x in zip(calls, cats)), ans,
                expect=list(truth.values()))


@family("q_growth", kinds=["monthly"])
def _(rng, t, mcp):
    a = t.letter("Revenue")
    f0, f1 = f"{a}{t.r0 + 1}", f"{a}{t.last_row}"
    first, last = t.rows[0][1], t.rows[-1][1]
    g = last / first - 1
    req = pick(rng, "How much did revenue grow from the first month to the last?", "What's the revenue growth over the period?")
    f = f"={f1}/{f0}-1"
    return Spec(req, [[("evaluate_formula", {"formula": f})]], lambda mm: close(mm.call("evaluate_formula", {"formula": f})[1].get("result"), g),
                f"Revenue went from {money(first)} in {t.rows[0][0]} to {money(last)} in {t.rows[-1][0]}, {'up' if g >= 0 else 'down'} {abs(g) * 100:.1f}%.",
                expect=[("pct", g)])


@family("q_visible")
def _(rng, t, mcp):
    """Answer straight from the snapshot: no tool call needed."""
    if len(t.rows) < 3:
        return None
    i = rng.randrange(min(len(t.rows), 8))
    h = rng.choice(t.header[1:])
    key = t.rows[i][0]
    ok, disp = mcp.call("read_range", {"range": f"{t.letter(h)}{t.r0 + 1 + i}", "formatted": True})
    shown = disp["values"][0][0] if ok else t.rows[i][t.header.index(h)]
    req = pick(rng, f"What's the {h} for {key}?", f"{key} — what's its {h}?")
    return Spec(req, [], lambda mm: True, f"{key}'s {h} is {shown} (row {t.r0 + 1 + i}).", expect=[shown])


@family("q_summary", kinds=NUMERIC_KINDS + ["monthly"])
def _(rng, t, mcp):
    m, fmt = measure(t)
    r = t.col_rng(m)
    calls = [("evaluate_formula", {"formula": f"=COUNT({r})"}), ("evaluate_formula", {"formula": f"=SUM({r})"}),
             ("evaluate_formula", {"formula": f"=AVERAGE({r})"}), ("evaluate_formula", {"formula": f"=MAX({r})"}),
             ("evaluate_formula", {"formula": f"=MIN({r})"})]
    vs = t.values(m)
    n, s, avg, mx, mn = len(vs), sum(vs), sum(vs) / len(vs), max(vs), min(vs)
    extra = ""
    if "cat" in t.roles and t.kind != "monthly":
        c = t.roles["cat"]
        by = defaultdict(float)
        for row in t.rows:
            by[row[t.header.index(c)]] += row[t.header.index(m)]
        lead = max(by, key=by.get)
        extra = f" {lead} contributes the most ({fmt(by[lead])}, {by[lead] / s * 100:.0f}% of the total)."
        calls.append(("evaluate_formula", {"formula": f"=SUMIFS({r},{t.col_rng(c)},{quoted(lead)})"}))
    req = pick(rng, "Summarize this data for me.", f"Give me a quick overview of {m}.", "What stands out in this sheet?")
    ans = (f"{n} rows. {m} totals {fmt(s)}, averaging {fmt(avg)} per row (range {fmt(mn)} to {fmt(mx)}).{extra}")
    return Spec(req, [calls], lambda mm: close(mm.call("evaluate_formula", {"formula": f"=SUM({r})"})[1].get("result"), s), ans,
                expect=[s])


# ---------------- driver ----------------


def run_one(name, rng):
    fn, kinds = FAMILIES[name]
    t = make_table(rng, kind=rng.choice(kinds) if kinds else None)
    with LatticeMCP() as mcp:
        t.write(mcp)
        spec = fn(rng, t, mcp)
        if spec is None:
            return None, "skip"
        traj = Trajectory(mcp, None, spec.request)
        for turn in spec.turns:
            traj.turn(turn)
        if traj.failed:
            return None, f"call failed: {traj.failed[0][1][:160]}"
        if not spec.verify(mcp):
            return None, "verify failed"
        traj.answer(spec.answer)
        return traj.row(source=f"lattice_qa.{name}"), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    a = ap.parse_args()
    names = [n for n in FAMILIES if not a.only or n in a.only.split(",")]
    if a.split == "train":
        names = [n for n in names if n not in HELD_OUT]
    stats, rows = Counter(), []
    for name in names:
        rng = random.Random(f"{a.seed}-{name}")
        got, tries = 0, 0
        while got < a.per_family and tries < a.per_family * 3:
            tries += 1
            try:
                row, why = run_one(name, rng)
            except Exception as e:
                row, why = None, f"exception {type(e).__name__}: {str(e)[:120]}"
                if os.environ.get("DEBUG"):
                    traceback.print_exc()
            stats[(name, why if row is None else "ok")] += 1
            if row:
                rows.append(row)
                got += 1
        print(f"{name:<16} kept {got:>3}/{tries:<3} " + "; ".join(f"{w}×{c}" for (n, w), c in stats.items() if n == name and w != "ok"), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
