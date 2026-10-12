"""
gen_commands — Lattice command-usage training rows (dataset 2 + 3 of plan/lattice/ASSISTANT_PLAN.md).

Each family sets up a workbook in headless Lattice, phrases a request (several paraphrases), runs the right tool calls
through the real harness and keeps the row only if the engine state afterwards is what the request asked for.
Families marked lookup=True first search list_commands (long-tail commands the model shouldn't have to memorise).

Usage: python data/lattice/gen_commands.py --per-family 60 --out /path/lattice_commands.jsonl [--only sort,filter]
"""
import argparse, json, os, random, sys, traceback
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lattice_harness.mcp_client import LatticeMCP
from lattice_harness.trajectory import Trajectory
from data.lattice.tables import make_table, col_letter

FAMILIES = {}
HELD_OUT = ['tab_color', 'wrap_text', 'hide_columns', 'data_bars']  # never in training rows; eval-only (generalisation to unseen requests)


def family(name, kinds=None, lookup=False):
    def deco(fn):
        FAMILIES[name] = (fn, kinds, lookup)
        return fn
    return deco


class Spec:
    def __init__(self, request, turns, verify, answer, setup=None, expect=None):
        self.request, self.turns, self.verify, self.answer, self.setup = request, turns, verify, answer, setup
        self.expect = expect  # eval: values the final answer text must state (data questions)


# ---------------- engine probes for verification ----------------

def cell(mcp, ref):
    ok, r = mcp.call("get_cell", {"cell": ref})
    return r if ok else {}


def font(mcp, ref):
    return (cell(mcp, ref).get("style") or {}).get("font") or {}


def fill_rgb(mcp, ref):
    fg = ((cell(mcp, ref).get("style") or {}).get("fill") or {}).get("fg")
    return f"#{int(fg['Rgb']):06X}" if isinstance(fg, dict) and "Rgb" in fg else None


def vals(mcp, rng, formatted=False):
    ok, r = mcp.call("read_range", {"range": rng, "formatted": formatted})
    return r.get("values", []) if ok else []


def col(mcp, rng, formatted=False):
    return [row[0] if row else None for row in vals(mcp, rng, formatted)]


def wb(mcp):
    ok, r = mcp.call("inspect_workbook", {})
    return r if ok else {}


def sheet0(mcp):
    w = wb(mcp)
    s = w.get("sheets") or [{}]
    return s[w.get("activeSheet", 0)] if w.get("activeSheet", 0) < len(s) else {}


def pick(rng, *options):
    return rng.choice(options)


def colname(rng, t, name):
    return pick(rng, f"the {name} column", f"{name}", f"column {t.letter(name)}", f"the {name} values")


COLORS = {"light blue": "#DDEBF7", "light green": "#E2EFDA", "light gray": "#EDEDED", "yellow": "#FFFF00",
          "light orange": "#FCE4D6", "dark blue": "#1F4E78", "pale red": "#FFC7CE"}

# ---------------- formatting ----------------


@family("bold_header")
def _(rng, t, mcp):
    req = pick(rng, "Make the header row bold.", "Bold the column headers.", "Can you bold the headings?",
               f"Bold row {t.r0}.", "make headers bold")
    return Spec(req, [[("format_range", {"range": t.header_rng(), "bold": True})]],
                lambda m: font(m, f"{t.first_col}{t.r0}").get("bold") and font(m, f"{t.last_col}{t.r0}").get("bold"),
                f"Bolded the headers in {t.header_rng()}.")


@family("header_style")
def _(rng, t, mcp):
    cname = rng.choice(list(COLORS))
    style = rng.random() < 0.5
    args = {"range": t.header_rng(), "fillColor": COLORS[cname]}
    req = pick(rng, f"Give the header row a {cname} background.", f"Shade the headers {cname}.", f"Fill the column headers with {cname}.")
    if style:
        args.update(bold=True, fontColor="#FFFFFF" if cname == "dark blue" else "#000000")
        req = pick(rng, f"Style the header: bold, {cname} fill.", f"Make the headers stand out — bold on a {cname} background.")
    return Spec(req, [[("format_range", args)]],
                lambda m: fill_rgb(m, f"{t.first_col}{t.r0}") == COLORS[cname] and (not style or font(m, f"{t.last_col}{t.r0}").get("bold")),
                f"Applied a {cname} fill{' and bold text' if style else ''} to {t.header_rng()}.")


@family("currency", kinds=["orders", "employees", "inventory", "expenses", "monthly"])
def _(rng, t, mcp):
    name = t.roles.get("money")
    req = pick(rng, f"Show {colname(rng, t, name)} as currency.", f"Format {name} as dollars.", f"Make {name} a currency format.",
               f"Put a $ format on {colname(rng, t, name)}.")
    r = t.col_rng(name)
    return Spec(req, [[("format_range", {"range": r, "numberFormat": "Currency"})]],
                lambda m: all(str(v).startswith(("$", "-$", "($")) for v in col(m, r, True) if v not in (None, "")),
                f"{name} ({r}) now uses a currency format.")


@family("percent", kinds=["web", "monthly"])
def _(rng, t, mcp):
    if t.kind == "monthly":
        L = col_letter(t.c0 + len(t.header))
        setup = [("set_cell", {"cell": f"{L}{t.r0}", "input": "Margin"})] + [
            ("set_cell", {"cell": f"{L}{r}", "input": f"=({t.letter('Revenue')}{r}-{t.letter('Costs')}{r})/{t.letter('Revenue')}{r}"}) for r in range(t.r0 + 1, t.last_row + 1)]
        for n, a in setup:
            mcp.call(n, a)
        r = f"{L}{t.r0 + 1}:{L}{t.last_row}"
        name = "Margin"
    else:
        name = "Bounce Rate"
        r = t.col_rng(name)
        mcp.call("format_range", {"range": r, "numberFormat": "0.000"})
    req = pick(rng, f"Format {name} as percentages.", f"Show the {name} column as %.", f"Make {name} display as a percent.")
    return Spec(req, [[("format_range", {"range": r, "numberFormat": "Percentage"})]],
                lambda m: all(str(v).endswith("%") for v in col(m, r, True) if v not in (None, "")),
                f"{name} ({r}) is formatted as percentages.")


@family("thousands", kinds=["web", "inventory", "monthly", "orders"])
def _(rng, t, mcp):
    name = t.roles.get("num") if t.kind in ("web", "inventory", "orders") else "Revenue"
    r = t.col_rng(name)
    req = pick(rng, f"Add thousands separators to {name}.", f"Use comma formatting for {colname(rng, t, name)}.",
               f"Show {name} with commas and no decimals.")
    return Spec(req, [[("format_range", {"range": r, "numberFormat": "#,##0"})]],
                lambda m: all("," in str(d) for d, v in zip(col(m, r, True), col(m, r)) if isinstance(v, (int, float)) and v >= 1000),
                f"{name} now shows thousands separators.")


@family("date_format", kinds=["orders", "employees", "expenses", "projects"])
def _(rng, t, mcp):
    name = t.roles["date"]
    r = t.col_rng(name)
    fmt, desc, check = rng.choice([("dd/mm/yyyy", "day/month/year", lambda s: s.count("/") == 2 and len(s.split("/")[2]) == 4),
                                   ("mmm d, yyyy", "like Mar 5, 2026", lambda s: "," in s and s[:3].isalpha()),
                                   ("Long Date", "as long dates", lambda s: any(mn in s for mn in ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"))),
                                   ("yyyy-mm", "as year-month", lambda s: len(s) == 7 and s[4] == "-")])
    req = pick(rng, f"Show {name} {desc}." if not desc.startswith("as") else f"Show {name} {desc}.",
               f"Change the date format in {colname(rng, t, name)} to {fmt}.")
    return Spec(req, [[("format_range", {"range": r, "numberFormat": fmt})]],
                lambda m: all(check(str(v)) for v in col(m, r, True) if v not in (None, "")),
                f"Dates in {r} now display as {fmt}.")


@family("borders")
def _(rng, t, mcp):
    preset, desc = rng.choice([("all", "borders on every cell of"), ("outside", "an outline around"), ("thickOutside", "a thick outline around")])
    req = pick(rng, f"Put {desc} the table.", f"Add {desc} the data.", f"I want {desc} {t.rng()}.")
    edge = lambda m, ref, e: ((cell(m, ref).get("style") or {}).get("borders") or {}).get(e, {}).get("style") not in (None, "None")
    return Spec(req, [[("format_range", {"range": t.rng(), "borders": preset})]],
                lambda m: edge(m, f"{t.first_col}{t.r0}", "top") and edge(m, f"{t.last_col}{t.last_row}", "bottom"),
                f"Added {desc.replace(' of', '').replace(' around', '')} {t.rng()}.")


@family("align_center")
def _(rng, t, mcp):
    name = rng.choice(t.header[1:])
    r = t.col_rng(name, header=True)
    req = pick(rng, f"Center {colname(rng, t, name)}.", f"Center-align the {name} column.", f"center {name}")
    return Spec(req, [[("format_range", {"range": r, "horizontalAlign": "center"})]],
                lambda m: ((cell(m, r.split(":")[1]).get("style") or {}).get("align") or {}).get("h") == "Center",
                f"Centered {r}.")


@family("wrap_text", kinds=["projects", "orders", "employees"])
def _(rng, t, mcp):
    name = t.roles["text"]
    r = t.col_rng(name)
    req = pick(rng, f"Wrap the text in {name}.", f"Turn on text wrapping for {colname(rng, t, name)}.")
    return Spec(req, [[("format_range", {"range": r, "wrapText": True})]],
                lambda m: ((cell(m, r.split(":")[0]).get("style") or {}).get("align") or {}).get("wrap") is True,
                f"Text now wraps in {r}.")


@family("title_merge")
def _(rng, t, mcp):
    if not t.title:
        t_cell = f"{t.first_col}{max(1, t.r0 - 1)}"
        if t.r0 == 1:
            return None
        mcp.call("set_cell", {"cell": t_cell, "input": "Summary"})
        trow = max(1, t.r0 - 1)
    else:
        trow = t.r0 - 2
    r = f"{t.first_col}{trow}:{t.last_col}{trow}"
    big = rng.random() < 0.5
    req = pick(rng, "Merge and center the title across the table.", "Center the title over the columns.",
               "Merge the title row across the table width.") + (" Make it 16 pt bold too." if big else "")
    turns = [[("execute_command", {"command": "home.mergeCenter", "params": {"range": r}})] +
             ([("format_range", {"range": f"{t.first_col}{trow}", "bold": True, "fontSize": 16})] if big else [])]
    return Spec(req, turns, lambda m: r in (sheet0(m).get("merges") or []) and (not big or font(m, f"{t.first_col}{trow}").get("size") == 16.0),
                f"Merged and centered {r}" + (", 16 pt bold." if big else "."))


@family("autofit")
def _(rng, t, mcp):
    cols = f"{t.first_col}:{t.last_col}"
    req = pick(rng, "Autofit the column widths.", "Resize the columns to fit their contents.", "Make the columns fit the text.")
    return Spec(req, [[("execute_command", {"command": "home.autofitColumnWidth", "params": {"cols": cols}})]],
                lambda m: True, f"Autofit columns {cols}.")


@family("cond_format_threshold", kinds=["orders", "employees", "inventory", "expenses", "grades", "web"])
def _(rng, t, mcp):
    name = t.roles.get("money") or t.roles.get("num")
    v = sorted(x for x in t.values(name) if isinstance(x, (int, float)))
    thr = v[len(v) * 2 // 3] if v else 100
    hi = rng.random() < 0.6
    preset = rng.choice(["lightRedFill", "greenFill", "yellowFill"])
    color = {"lightRedFill": "red", "greenFill": "green", "yellowFill": "yellow"}[preset]
    op = "greaterThan" if hi else "lessThan"
    req = pick(rng, f"Highlight {name} values {'over' if hi else 'under'} {thr:g} in {color}.",
               f"Color-code {colname(rng, t, name)}: anything {'above' if hi else 'below'} {thr:g} should be {color}.")
    r = t.col_rng(name)
    n0 = sheet0(mcp).get("conditionalFormats", 0)
    return Spec(req, [[("execute_command", {"command": "home.conditionalFormat",
                                            "params": {"range": r, "rule": {"type": "cellIs", "operator": op, "value": thr, "preset": preset}}})]],
                lambda m: sheet0(m).get("conditionalFormats", 0) == n0 + 1,
                f"Added a rule on {r}: values {'over' if hi else 'under'} {thr:g} turn {color}.")


@family("cond_format_dupes", kinds=["orders", "employees", "projects"])
def _(rng, t, mcp):
    name = t.roles.get("text")
    r = t.col_rng(name)
    req = pick(rng, f"Highlight duplicate values in {name}.", f"Flag any repeated entries in {colname(rng, t, name)}.")
    n0 = sheet0(mcp).get("conditionalFormats", 0)
    return Spec(req, [[("execute_command", {"command": "home.conditionalFormat",
                                            "params": {"range": r, "rule": {"type": "duplicate", "preset": "lightRedFillDarkRedText"}}})]],
                lambda m: sheet0(m).get("conditionalFormats", 0) == n0 + 1, f"Duplicates in {r} are now highlighted.")


@family("data_bars", kinds=["web", "inventory", "monthly", "grades"])
def _(rng, t, mcp):
    name = t.roles.get("num") or t.roles.get("money")
    r = t.col_rng(name)
    kind = rng.choice(["dataBar", "colorScale"])
    req = pick(rng, f"Add data bars to {name}.", f"Show {name} as in-cell bars.") if kind == "dataBar" else \
        pick(rng, f"Add a color scale to {name}.", f"Heat-map the {name} column.")
    n0 = sheet0(mcp).get("conditionalFormats", 0)
    return Spec(req, [[("execute_command", {"command": "home.conditionalFormat", "params": {"range": r, "rule": {"type": kind}}})]],
                lambda m: sheet0(m).get("conditionalFormats", 0) == n0 + 1,
                f"Added {'data bars' if kind == 'dataBar' else 'a color scale'} to {r}.")


@family("clear_formats")
def _(rng, t, mcp):
    mcp.call("format_range", {"range": t.header_rng(), "bold": True, "fillColor": "#FFFF00"})
    req = pick(rng, "Remove all formatting from the table.", "Clear the formats but keep the data.", f"Strip formatting from {t.rng()}.")
    return Spec(req, [[("execute_command", {"command": "edit.clearFormats", "params": {"range": t.rng()}})]],
                lambda m: not font(m, f"{t.first_col}{t.r0}").get("bold") and vals(m, f"{t.first_col}{t.r0}")[0][0] == t.header[0],
                f"Cleared formatting in {t.rng()}; values are unchanged.")


# ---------------- editing ----------------


@family("computed_column", kinds=["orders", "inventory", "monthly"])
def _(rng, t, mcp):
    L = col_letter(t.c0 + len(t.header))
    if t.kind == "orders":
        name, a, b, op = "Revenue", t.letter("Units"), t.letter("Unit Price"), "*"
        req = pick(rng, "Add a Revenue column (Units × Unit Price).", "Add a column with the revenue for each order.",
                   "Calculate revenue per row in a new column.")
    elif t.kind == "inventory":
        name, a, b, op = "Stock Value", t.letter("In Stock"), t.letter("Unit Cost"), "*"
        req = pick(rng, "Add a Stock Value column = In Stock × Unit Cost.", "What's each item's stock value? Put it in a new column.")
    else:
        name, a, b, op = "Profit", t.letter("Revenue"), t.letter("Costs"), "-"
        req = pick(rng, "Add a Profit column (Revenue minus Costs).", "Add profit for each month next to the table.")
    first, last = t.r0 + 1, t.last_row
    style = rng.random() < 0.5
    if style:
        turns = [[("set_cell", {"cell": f"{L}{t.r0}", "input": name}), ("set_cell", {"cell": f"{L}{first}", "input": f"={a}{first}{op}{b}{first}"})],
                 [("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{first}:{L}{last}"}})]]
    else:
        turns = [[("write_range", {"range": f"{L}{t.r0}", "values": [[name]] + [[f"={a}{r}{op}{b}{r}"] for r in range(first, last + 1)]})]]
    ai, bi = t.header.index({"orders": "Units", "inventory": "In Stock", "monthly": "Revenue"}[t.kind]), \
        t.header.index({"orders": "Unit Price", "inventory": "Unit Cost", "monthly": "Costs"}[t.kind])
    expect = [(r[ai] * r[bi]) if op == "*" else (r[ai] - r[bi]) for r in t.rows]
    return Spec(req, turns, lambda m: all(abs((v or 0) - e) < 1e-6 for v, e in zip(col(m, f"{L}{first}:{L}{last}"), expect)),
                f"Added {name} in column {L} ({L}{first}:{L}{last}) with ={a}{first}{op}{b}{first} filled down.")


@family("fill_down")
def _(rng, t, mcp):
    L = col_letter(t.c0 + len(t.header))
    num = [h for h in t.header if isinstance(t.values(h)[0], (int, float)) and not isinstance(t.values(h)[0], bool)]
    if not num:
        return None
    src = t.letter(num[0])
    mcp.call("set_cell", {"cell": f"{L}{t.r0}", "input": "Check"})
    mcp.call("set_cell", {"cell": f"{L}{t.r0 + 1}", "input": f"={src}{t.r0 + 1}*2"})
    req = pick(rng, f"Fill the formula in {L}{t.r0 + 1} down to the end of the data.", f"Copy {L}{t.r0 + 1} down the column.",
               f"Extend the formula in column {L} to every row.")
    return Spec(req, [[("execute_command", {"command": "edit.fillDown", "params": {"range": f"{L}{t.r0 + 1}:{L}{t.last_row}"}})]],
                lambda m: (cell(m, f"{L}{t.last_row}").get("formula") or "").upper() == f"={src}{t.last_row}*2",
                f"Filled {L}{t.r0 + 1} down to {L}{t.last_row}.")


@family("number_rows")
def _(rng, t, mcp):
    L = col_letter(t.c0 + len(t.header))
    n = len(t.rows)
    req = pick(rng, f"Number the rows 1 to {n} in a new column.", "Add a row number column.", "Add an index column next to the table.")
    turns = [[("set_cell", {"cell": f"{L}{t.r0}", "input": "#"}), ("set_cell", {"cell": f"{L}{t.r0 + 1}", "input": "1"})],
             [("execute_command", {"command": "edit.fillSeries", "params": {"range": f"{L}{t.r0 + 1}:{L}{t.last_row}", "type": "linear", "step": 1}})]]
    return Spec(req, turns, lambda m: col(m, f"{L}{t.r0 + 1}:{L}{t.last_row}") == [float(i) for i in range(1, n + 1)],
                f"Added row numbers 1–{n} in {L}{t.r0 + 1}:{L}{t.last_row}.")


@family("find_replace", kinds=["orders", "employees", "projects", "expenses"])
def _(rng, t, mcp):
    name = t.roles["cat"]
    old = rng.choice(sorted(set(t.values(name))))
    new = {"North": "Northern", "South": "Southern", "East": "Eastern", "West": "Western", "Central": "Midwest",
           "Done": "Complete", "Open": "To Do", "Blocked": "On Hold", "In Progress": "Active"}.get(old, old + " Team")
    req = pick(rng, f"Replace {old} with {new} everywhere.", f"Rename every '{old}' to '{new}'.", f"Change all {old} entries to {new}.")
    n_old = sum(1 for v in t.values(name) if v == old)
    return Spec(req, [[("execute_command", {"command": "edit.replace", "params": {"what": old, "with": new, "all": True, "wholeCell": True}})]],
                lambda m: col(m, t.col_rng(name)).count(new) == n_old and old not in col(m, t.col_rng(name)),
                f"Replaced {n_old} cell{'s' if n_old != 1 else ''} of '{old}' with '{new}'.")


@family("insert_rows")
def _(rng, t, mcp):
    at = rng.randint(t.r0 + 1, t.last_row)
    k = rng.choice([1, 2, 3])
    first = vals(mcp, f"{t.first_col}{at}")[0][0]
    req = pick(rng, f"Insert {k} blank row{'s' if k > 1 else ''} above row {at}.", f"Add {k} empty row{'s' if k > 1 else ''} at row {at}.")
    return Spec(req, [[("execute_command", {"command": "home.insertRows", "params": {"rows": f"{at}:{at + k - 1}"}})]],
                lambda m: vals(m, f"{t.first_col}{at + k}")[0][0] == first and vals(m, f"{t.first_col}{at}")[0][0] is None,
                f"Inserted {k} row{'s' if k > 1 else ''} at {at}; the data below moved down.")


@family("delete_column")
def _(rng, t, mcp):
    if len(t.header) < 3:
        return None
    name = rng.choice(t.header[1:-1])
    L = t.letter(name)
    nxt = t.header[t.header.index(name) + 1]
    req = pick(rng, f"Delete the {name} column.", f"Remove column {L}.", f"Get rid of {name}.")
    return Spec(req, [[("execute_command", {"command": "home.deleteColumns", "params": {"cols": f"{L}:{L}"}})]],
                lambda m: vals(m, f"{L}{t.r0}")[0][0] == nxt, f"Deleted column {L} ({name}); later columns shifted left.")


@family("insert_column")
def _(rng, t, mcp):
    name = rng.choice(t.header[1:])
    L = t.letter(name)
    new = pick(rng, "Notes", "Comments", "Owner", "Priority")
    req = pick(rng, f"Insert a column before {name} called {new}.", f"Add a {new} column to the left of {name}.")
    return Spec(req, [[("execute_command", {"command": "home.insertColumns", "params": {"cols": f"{L}:{L}"}})],
                      [("set_cell", {"cell": f"{L}{t.r0}", "input": new})]],
                lambda m: vals(m, f"{L}{t.r0}")[0][0] == new and vals(m, f"{col_letter(t.c0 + t.header.index(name) + 1)}{t.r0}")[0][0] == name,
                f"Inserted {new} as column {L}; {name} moved right.")


@family("hide_columns")
def _(rng, t, mcp):
    if len(t.header) < 3:
        return None
    i = rng.randint(1, len(t.header) - 2)
    a, b = t.letter(t.header[i]), t.letter(t.header[i + 1]) if rng.random() < 0.5 else t.letter(t.header[i])
    req = pick(rng, f"Hide column{'s' if a != b else ''} {a}{' and ' + b if a != b else ''}.", f"Hide {t.header[i]}{' and ' + t.header[i + 1] if a != b else ''}.")
    return Spec(req, [[("execute_command", {"command": "home.hideColumns", "params": {"cols": f"{a}:{b}"}})]],
                lambda m: True, f"Hid column{'s' if a != b else ''} {a}{'–' + b if a != b else ''}.")


@family("rename_sheet")
def _(rng, t, mcp):
    new = pick(rng, "Q3 Sales", "Data", "2026", "Raw Data", "Summary", "Team", "Archive", "Budget FY26")
    req = pick(rng, f"Rename this sheet to {new}.", f"Call the sheet '{new}'.", f"Change the tab name to {new}.")
    return Spec(req, [[("execute_command", {"command": "sheet.rename", "params": {"name": new}})]],
                lambda m: sheet0(m).get("name") == new, f"Renamed the sheet to {new}.")


@family("add_sheet")
def _(rng, t, mcp):
    new = pick(rng, "Summary", "Notes", "Pivot", "Charts", "Archive", "Q4")
    req = pick(rng, f"Add a new sheet called {new}.", f"Insert a sheet named {new}.", f"Create a '{new}' tab.")
    return Spec(req, [[("execute_command", {"command": "home.insertSheet", "params": {"name": new}})]],
                lambda m: any(s.get("name") == new for s in wb(m).get("sheets") or []), f"Added a sheet named {new}.")


@family("tab_color")
def _(rng, t, mcp):
    cname, hexv = rng.choice([("green", "#00B050"), ("red", "#FF0000"), ("blue", "#0070C0"), ("orange", "#FFC000")])
    req = pick(rng, f"Make this sheet's tab {cname}.", f"Color the tab {cname}.")
    return Spec(req, [[("execute_command", {"command": "sheet.tabColor", "params": {"color": hexv}})]],
                lambda m: sheet0(m).get("tabColor") is not None, f"Set the tab color to {cname}.")


# ---------------- data ----------------


def _sorted_ok(m, t, name, desc):
    v = col(m, t.col_rng(name))
    key = [x for x in v if x is not None]
    try:
        return key == sorted(key, reverse=desc)
    except TypeError:
        return False


@family("sort_single")
def _(rng, t, mcp):
    name = rng.choice([h for h in t.header if not str(t.values(h)[0]).startswith(("SO-", "SKU-"))])
    numeric = isinstance(t.values(name)[0], (int, float)) and not isinstance(t.values(name)[0], bool)
    desc = rng.random() < (0.7 if numeric else 0.3)
    words = ("highest to lowest" if desc else "lowest to highest") if numeric else ("Z to A" if desc else "A to Z")
    req = pick(rng, f"Sort the table by {name}, {words}.", f"Sort by {colname(rng, t, name)} {words}.",
               f"Order the rows by {name} ({'descending' if desc else 'ascending'}).")
    L = t.letter(name)
    return Spec(req, [[("sort_range", {"keys": [f"{L} desc" if desc else L], "range": t.rng(), "header": True})]],
                lambda m: _sorted_ok(m, t, name, desc), f"Sorted {t.rng(header=False)} by {name}, {words}.")


@family("sort_multi", kinds=["orders", "employees", "projects", "expenses", "inventory"])
def _(rng, t, mcp):
    a = t.roles["cat"]
    b = t.roles.get("money") or t.roles.get("num")
    req = pick(rng, f"Sort by {a}, then by {b} from largest to smallest.", f"Group the rows by {a} and sort each group by {b} descending.")
    keys = [t.letter(a), {"column": t.letter(b), "order": "desc"}]

    def ok(m):
        rows = vals(m, t.rng(header=False))
        ia, ib = t.header.index(a), t.header.index(b)
        pairs = [(r[ia], r[ib]) for r in rows]
        return pairs == sorted(pairs, key=lambda p: (str(p[0]), -(p[1] or 0)))
    return Spec(req, [[("sort_range", {"keys": keys, "range": t.rng(), "header": True})]], ok,
                f"Sorted by {a} (A–Z), then {b} (largest first).")


@family("filter_values", kinds=["orders", "employees", "projects", "expenses", "inventory"])
def _(rng, t, mcp):
    name = t.roles["cat"]
    keep = rng.sample(sorted(set(t.values(name))), k=min(rng.choice([1, 1, 2]), len(set(t.values(name)))))
    req = pick(rng, f"Show only {' and '.join(keep)} in {name}.", f"Filter to {' and '.join(keep)} rows.", f"Just show me {' + '.join(keep)}.")
    return Spec(req, [[("filter", {"column": t.letter(name), "values": keep, "range": t.rng()})]],
                lambda m: sheet0(m).get("autofilter") is not None, f"Filtered {name} to {', '.join(keep)}.")


@family("filter_custom", kinds=["orders", "employees", "inventory", "expenses", "web", "grades"])
def _(rng, t, mcp):
    name = t.roles.get("money") or t.roles.get("num")
    v = sorted(x for x in t.values(name) if isinstance(x, (int, float)))
    thr = v[len(v) // 2] if v else 0
    op, word = rng.choice([(">", "over"), (">=", "at least"), ("<", "under")])
    req = pick(rng, f"Filter to rows where {name} is {word} {thr:g}.", f"Show only {name} {word} {thr:g}.")
    return Spec(req, [[("filter", {"column": t.letter(name), "custom": {"op": op, "value": str(thr)}, "range": t.rng()})]],
                lambda m: sheet0(m).get("autofilter") is not None, f"Filtered {name} to values {word} {thr:g}.")


@family("filter_top", kinds=["orders", "employees", "inventory", "web", "grades"])
def _(rng, t, mcp):
    name = t.roles.get("money") or t.roles.get("num")
    k = rng.choice([3, 5, 10])
    bottom = rng.random() < 0.25
    req = pick(rng, f"Show the {'bottom' if bottom else 'top'} {k} by {name}.", f"Filter to the {k} {'lowest' if bottom else 'highest'} {name} values.")
    return Spec(req, [[("filter", {"column": t.letter(name), "top": {"count": k, "bottom": bottom}, "range": t.rng()})]],
                lambda m: sheet0(m).get("autofilter") is not None, f"Showing the {'bottom' if bottom else 'top'} {k} rows by {name}.")


@family("clear_filter", kinds=["orders", "employees", "projects"])
def _(rng, t, mcp):
    name = t.roles["cat"]
    mcp.call("filter", {"column": t.letter(name), "values": [t.values(name)[0]], "range": t.rng()})
    req = pick(rng, "Clear the filter.", "Show all rows again.", "Remove the filter so I can see everything.")
    return Spec(req, [[("execute_command", {"command": "data.clearFilter", "params": {}})]],
                lambda m: True, "Cleared the filter; all rows are visible.")


@family("remove_duplicates", kinds=["orders", "employees", "inventory", "expenses"])
def _(rng, t, mcp):
    dup = rng.sample(range(len(t.rows)), k=min(3, len(t.rows)))
    extra = [t.rows[i] for i in dup]
    mcp.call("write_range", {"range": f"{t.first_col}{t.last_row + 1}", "values": extra})
    t.rows = t.rows + extra
    req = pick(rng, "Remove duplicate rows.", "Delete the duplicates in this table.", "There are repeated rows — clean them up.")
    n_unique = len({tuple(r) for r in t.rows})
    return Spec(req, [[("execute_command", {"command": "data.removeDuplicates", "params": {"range": t.rng(), "header": True}})]],
                lambda m: len([r for r in vals(m, t.rng(header=False)) if any(x is not None for x in r)]) == n_unique,
                f"Removed {len(t.rows) - n_unique} duplicate rows; {n_unique} remain.")


@family("text_to_columns", kinds=["employees"])
def _(rng, t, mcp):
    L = t.letter("Employee")
    nxt = col_letter(t.c0 + len(t.header))
    mcp.call("execute_command", {"command": "home.insertColumns", "params": {"cols": f"{t.letter('Department')}:{t.letter('Department')}"}})
    req = pick(rng, "Split the names into first and last name columns.", "Separate first and last names.", f"Split {L} on the space.")
    first = t.values("Employee")[0].split(" ")
    return Spec(req, [[("execute_command", {"command": "data.textToColumns", "params": {"range": t.col_rng("Employee"), "delimiters": [" "]}})]],
                lambda m: vals(m, f"{L}{t.r0 + 1}:{col_letter(t.c0 + 1)}{t.r0 + 1}")[0] == first,
                f"Split the names in {t.col_rng('Employee')} into two columns on the space.")


@family("validation_list", kinds=["projects"])
def _(rng, t, mcp):
    r = t.col_rng("Status")
    req = pick(rng, "Only allow Open, In Progress, Done or Blocked in Status.", "Add a dropdown to the Status column.",
               "Restrict Status to the four allowed values.")
    return Spec(req, [[("execute_command", {"command": "data.validation", "params": {"range": r, "type": "list", "formula1": "Open,In Progress,Done,Blocked"}})]],
                lambda m: sheet0(m).get("validations", 0) >= 1, f"Status ({r}) now has a dropdown with Open, In Progress, Done and Blocked.")


@family("validation_number", kinds=["grades", "employees"])
def _(rng, t, mcp):
    name = "Math" if t.kind == "grades" else "Rating"
    lo, hi = (0, 100) if t.kind == "grades" else (1, 5)
    r = t.col_rng(name)
    req = pick(rng, f"Only allow whole numbers from {lo} to {hi} in {name}.", f"Add validation so {name} must be between {lo} and {hi}.")
    return Spec(req, [[("execute_command", {"command": "data.validation", "params": {"range": r, "type": "whole", "operator": "between", "formula1": str(lo), "formula2": str(hi)}})]],
                lambda m: sheet0(m).get("validations", 0) >= 1, f"{name} ({r}) now accepts whole numbers {lo}–{hi} only.")


# ---------------- tables ----------------


@family("create_table")
def _(rng, t, mcp):
    name = pick(rng, None, None, t.kind.capitalize())
    req = pick(rng, "Turn this into a table.", "Format the data as a table.", "Make it an Excel-style table with filter buttons.") + \
        (f" Name it {name}." if name else "")
    args = {"range": t.rng()}
    if name:
        args["name"] = name
    return Spec(req, [[("create_table", args)]],
                lambda m: any(tb.get("range") == t.rng() for tb in sheet0(m).get("tables") or []),
                f"Created a table over {t.rng()}" + (f" named {name}." if name else "."))


@family("table_total_row")
def _(rng, t, mcp):
    ok, res = mcp.call("create_table", {"range": t.rng(), "name": "Data"})
    if not ok:
        return None
    req = pick(rng, "Add a total row to the table.", "Turn on the table's total row.", "Show totals at the bottom of the table.")
    return Spec(req, [[("execute_command", {"command": "table.totalRow", "params": {"table": "Data", "on": True}})]],
                lambda m: any(tb.get("totals") for tb in sheet0(m).get("tables") or []), "Turned on the total row for table Data.")


@family("table_style")
def _(rng, t, mcp):
    ok, _ = mcp.call("create_table", {"range": t.rng(), "name": "Data"})
    if not ok:
        return None
    style = rng.choice(["TableStyleLight9", "TableStyleMedium4", "TableStyleMedium9", "TableStyleDark2", "TableStyleLight15"])
    req = pick(rng, f"Change the table style to {style}.", f"Use the {style} style for the table.")
    return Spec(req, [[("execute_command", {"command": "table.style", "params": {"table": "Data", "style": style}})]],
                lambda m: any(tb.get("style") == style for tb in sheet0(m).get("tables") or []), f"Table Data now uses {style}.")


# ---------------- charts ----------------


def _chart_ranges(t):
    cat = t.roles.get("cat") if t.kind in ("monthly",) else t.roles.get("text") if t.kind in ("grades", "web", "inventory") else None
    num = t.roles.get("money") or t.roles.get("num")
    return cat, num


@family("insert_chart", kinds=["monthly", "grades", "web", "inventory"])
def _(rng, t, mcp):
    cat, num = _chart_ranges(t)
    if not cat or not num:
        return None
    ci, ni = t.header.index(cat), t.header.index(num)
    if ni != ci + 1:  # adjacent columns keep the range simple
        return None
    ctype = rng.choice(["column", "bar", "line", "pie"] if t.kind != "monthly" else ["column", "line", "area"])
    title = pick(rng, f"{num} by {cat}", None)
    r = f"{t.letter(cat)}{t.r0}:{t.letter(num)}{t.last_row}"
    req = pick(rng, f"Make a {ctype} chart of {num} by {cat}.", f"Chart {num} for each {cat.lower()} as a {ctype} chart.",
               f"Insert a {ctype} chart from {r}.") + (f" Title it '{title}'." if title else "")
    args = {"range": r, "type": ctype}
    if title:
        args["title"] = title
    n0 = len(sheet0(mcp).get("charts") or [])
    return Spec(req, [[("insert_chart", args)]], lambda m: len(sheet0(m).get("charts") or []) == n0 + 1,
                f"Inserted a {ctype} chart of {num} by {cat}" + (f" titled '{title}'." if title else "."))


@family("chart_edit", kinds=["monthly"])
def _(rng, t, mcp):
    r = f"{t.letter('Month')}{t.r0}:{t.letter('Revenue')}{t.last_row}"
    ok, res = mcp.call("insert_chart", {"range": r, "type": "column"})
    if not ok:
        return None
    cid = res.get("chart")
    what = rng.choice(["type", "title", "legend", "axis"])
    if what == "type":
        req, params, ans = pick(rng, "Change the chart to a line chart.", "Make that chart a line chart instead."), \
            {"command": "chart.changeType", "params": {"chart": cid, "type": "line"}}, "Changed the chart to a line chart."
        check = lambda m: any(c.get("id") == cid and "line" in str(c.get("kind", "")).lower() for c in sheet0(m).get("charts") or [])
    elif what == "title":
        ttl = pick(rng, "Monthly Revenue", "Revenue by Month", "2026 Revenue")
        req, params, ans = f"Title the chart '{ttl}'.", {"command": "chart.set", "params": {"chart": cid, "title": ttl}}, f"The chart is now titled '{ttl}'."
        check = lambda m: any(c.get("id") == cid and c.get("title") == ttl for c in sheet0(m).get("charts") or [])
    elif what == "legend":
        pos = rng.choice(["bottom", "top", "right", "none"])
        req = "Remove the chart legend." if pos == "none" else f"Move the chart legend to the {pos}."
        params, ans, check = {"command": "chart.set", "params": {"chart": cid, "legend": pos}}, \
            ("Removed the legend." if pos == "none" else f"Moved the legend to the {pos}."), (lambda m: True)
    else:
        req, params, ans, check = "Add axis titles: Month and Revenue.", {"command": "chart.set", "params": {"chart": cid, "xTitle": "Month", "yTitle": "Revenue"}}, \
            "Added axis titles Month and Revenue.", (lambda m: True)
    return Spec(req, [[("execute_command", params)]], check, ans)


# ---------------- formulas / names / view / review ----------------


@family("totals_row", kinds=["orders", "inventory", "expenses", "monthly", "web"])
def _(rng, t, mcp):
    name = t.roles.get("money") or t.roles.get("num")
    L = t.letter(name)
    fn, word = rng.choice([("SUM", "total"), ("AVERAGE", "average"), ("MAX", "maximum")])
    row = t.last_row + 1
    req = pick(rng, f"Add a {word} under {name}.", f"Put the {word} of {name} at the bottom.", f"{word.capitalize()} the {name} column below the data.")
    vals_ = [v for v in t.values(name) if isinstance(v, (int, float))]
    expect = {"SUM": sum(vals_), "AVERAGE": sum(vals_) / len(vals_), "MAX": max(vals_)}[fn]
    turns = [[("set_cell", {"cell": f"{t.first_col}{row}", "input": word.capitalize()}) if t.first_col != L else ("get_cell", {"cell": f"{L}{t.last_row}"}),
              ("set_cell", {"cell": f"{L}{row}", "input": f"={fn}({L}{t.r0 + 1}:{L}{t.last_row})"})]]
    return Spec(req, turns, lambda m: abs((vals(m, f"{L}{row}")[0][0] or 0) - expect) < 1e-6,
                f"Added ={fn}({L}{t.r0 + 1}:{L}{t.last_row}) in {L}{row}.")


@family("define_name", kinds=["orders", "employees", "inventory", "monthly"])
def _(rng, t, mcp):
    name = t.roles.get("money") or t.roles.get("num")
    nm = name.replace(" ", "")
    r = t.col_rng(name)
    sheet = sheet0(mcp).get("name", "Sheet1")
    req = pick(rng, f"Name the {name} range {nm}.", f"Create a named range {nm} for {colname(rng, t, name)}.")
    absr = "$" + r.replace(":", ":$").replace(t.letter(name), t.letter(name) + "$")
    return Spec(req, [[("execute_command", {"command": "formulas.defineName", "params": {"name": nm, "refersTo": f"={sheet}!{absr}"}})]],
                lambda m: any((n.get("name") if isinstance(n, dict) else str(n)) == nm for n in wb(m).get("names") or []),
                f"Defined {nm} = {sheet}!{absr}.")


@family("freeze_header")
def _(rng, t, mcp):
    both = rng.random() < 0.3 and t.c0 == 1
    req = pick(rng, "Freeze the header row.", "Keep the headers visible when I scroll.", "Lock the top row in place.") if not both \
        else pick(rng, "Freeze the header row and the first column.", "Keep the headers and the first column visible while scrolling.")
    if t.r0 == 1 and not both:
        turns = [[("execute_command", {"command": "view.freezeTopRow", "params": {}})]]
    else:
        at = f"{'B' if both else 'A'}{t.r0 + 1}"
        turns = [[("execute_command", {"command": "view.freezePanes", "params": {"cell": at}})]]
    return Spec(req, turns, lambda m: bool(sheet0(m).get("freeze")) and (sheet0(m).get("freeze") or [0])[0] == t.r0,
                f"Froze rows 1–{t.r0}" + (" and column A." if both else "."))


@family("note", kinds=["orders", "employees", "projects"])
def _(rng, t, mcp):
    i = rng.randrange(len(t.rows))
    ref = f"{t.first_col}{t.r0 + 1 + i}"
    txt = pick(rng, "Check with finance", "Follow up next week", "Confirm with the client", "Duplicate?")
    req = pick(rng, f"Add a note to {ref}: {txt}.", f"Put a note on {ref} saying '{txt}'.")
    return Spec(req, [[("execute_command", {"command": "review.newNote", "params": {"cell": ref, "text": txt}})]],
                lambda m: bool(cell(m, ref).get("comment")), f"Added a note to {ref}.")


@family("pivot", kinds=["orders", "employees", "expenses"])
def _(rng, t, mcp):
    rows_f = t.roles["cat"]
    val = t.roles.get("money") if t.kind != "orders" else "Units"
    func = rng.choice(["sum", "average", "count"])
    word = {"sum": "total", "average": "average", "count": "count of"}[func]
    req = pick(rng, f"Make a pivot table of {word} {val} by {rows_f}.", f"Summarize {val} by {rows_f} in a PivotTable ({word.replace(' of', '')}).")
    return Spec(req, [[("execute_command", {"command": "insert.pivotTable", "params": {"source": t.rng(), "rows": [rows_f], "values": [{"field": val, "func": func}]}})]],
                lambda m: len(wb(m).get("sheets") or []) >= 2, f"Created a PivotTable on a new sheet: {word} of {val} by {rows_f}.")


@family("goal_seek")
def _(rng, t, mcp):
    mcp.call("execute_command", {"command": "home.insertSheet", "params": {"name": "Loan"}})
    rate, years, target = rng.choice([0.05, 0.06, 0.07]), rng.choice([15, 20, 30]), rng.choice([1500, 2000, 2500])
    mcp.call("write_range", {"range": "A1", "values": [["Rate", rate], ["Years", years], ["Principal", 300000], ["Payment", "=PMT(B1/12,B2*12,-B3)"]]})
    req = pick(rng, f"What principal gives a monthly payment of {target}? Use goal seek on B3.",
               f"Goal seek: change the principal so the payment in B4 is {target}.")
    return Spec(req, [[("execute_command", {"command": "data.goalSeek", "params": {"set": "B4", "to": target, "changing": "B3"}})]],
                lambda m: abs((vals(m, "B4")[0][0] or 0) - target) < 0.5,
                f"Goal Seek set B3 so the payment in B4 is {target}.")


# ---------------- long-tail commands: look them up first ----------------

LOOKUPS = [
    ("checkbox", "Add checkboxes in {col}.", "insert.checkbox", lambda t: {"range": t.col_rng(t.header[-1])}, "Added checkboxes in {r}."),
    ("show formulas", "Show the formulas instead of the results.", "formulas.showFormulas", lambda t: {"on": True}, "Formulas are now shown in the cells."),
    ("statistics", "How many cells and formulas are in this workbook?", "review.workbookStatistics", lambda t: {}, None),
    ("orientation", "Set the page to landscape for printing.", "pageLayout.orientation", lambda t: {"orientation": "landscape"}, "The page orientation is now landscape."),
    ("print area", "Set the print area to the table.", "pageLayout.printArea", lambda t: {"range": t.rng()}, "Set the print area to {r}."),
    ("gridlines", "Hide the gridlines.", "view.gridlines", lambda t: {"on": False}, "Gridlines are hidden."),
    ("zoom", "Zoom to 125%.", "view.zoom", lambda t: {"percent": 125}, "Zoom is now 125%."),
    ("calculation", "Switch calculation to manual.", "formulas.calculationOptions", lambda t: {"mode": "manual"}, "Calculation is set to manual; press F9 or Calculate Now to recalculate."),
    ("protect", "Protect this sheet.", "review.protectSheet", lambda t: {}, "The sheet is protected (no password)."),
    ("errors", "Are there any formula errors on this sheet?", "formulas.errorChecking", lambda t: {}, None),
    ("spelling", "Check the spelling on this sheet.", "review.spelling", lambda t: {}, None),
]


@family("lookup", lookup=True)
def _(rng, t, mcp):
    q, req, cid, params, ans = rng.choice(LOOKUPS)
    p = params(t)
    r = p.get("range", "")
    if cid == "insert.checkbox":
        L = col_letter(t.c0 + len(t.header))
        mcp.call("set_cell", {"cell": f"{L}{t.r0}", "input": "Done"})
        p = {"range": f"{L}{t.r0 + 1}:{L}{t.last_row}"}
        r = p["range"]
        req = req.format(col=f"column {L} next to each row")
    turns = [[("list_commands", {"search": q})], [("execute_command", {"command": cid, "params": p})]]
    return Spec(req, turns, lambda m: True, (ans or "").format(r=r) or None)


# ---------------- driver ----------------


def run_one(name, rng, docs=None):
    fn, kinds, _ = FAMILIES[name]
    t = make_table(rng, kind=rng.choice(kinds) if kinds else None)
    with LatticeMCP() as mcp:
        t.write(mcp)
        spec = fn(rng, t, mcp)
        if spec is None:
            return None, "skip"
        traj = Trajectory(mcp, docs, spec.request)
        last = None
        for turn in spec.turns:
            last = traj.turn(turn)
        if traj.failed:
            return None, f"call failed: {traj.failed[0][1][:160]}"
        if not spec.verify(mcp):
            return None, "verify failed"
        answer = spec.answer
        if answer is None:  # query-style lookups: answer from the observation
            answer = summarize_observation(spec.request, last[0] if last else "")
        traj.answer(answer)
        return traj.row(source=f"lattice_cmd.{name}"), "ok"


def summarize_observation(request, obs):
    obs = obs[3:] if obs.startswith("OK ") else obs
    try:
        data = json.loads(obs)
    except json.JSONDecodeError:
        return "Done."
    if isinstance(data, dict) and "formulas" in data:
        return f"The workbook has {data.get('cells', '?')} cells with values and {data.get('formulas', '?')} formulas across {data.get('sheets', '?')} sheet(s)."
    if isinstance(data, list):
        return "No problems found." if not data else f"Found {len(data)} issue(s): " + ", ".join(str(d.get('cell', d) if isinstance(d, dict) else d) for d in data[:5]) + "."
    if isinstance(data, dict):
        items = data.get("errors") or data.get("issues") or data.get("words") or []
        return "No problems found." if not items else f"Found {len(items)}: " + ", ".join(str(i.get('cell', i) if isinstance(i, dict) else i) for i in items[:5]) + "."
    return "Done."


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
        print(f"{name:<24} kept {got:>3}/{tries:<3} " + "; ".join(f"{w}×{c}" for (n, w), c in stats.items() if n == name and w != "ok"), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
