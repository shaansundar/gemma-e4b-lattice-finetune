"""
Assistant prompt: a fixed system prefix (KV-cached by the app once per session) and a per-request user message that
starts with a compact workbook context block. Training rows and the shipped app build messages with these functions.
"""
import json, os

from .backend import render_grid, render_workbook, split_ref, col_letter

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = json.load(open(os.path.join(HERE, "assistant_tools.json")))
PREVIEW_ROWS, PREVIEW_COLS = 12, 10

def tool_list(tools):
    """Compact text signatures generated from assistant_tools.json: the model is trained on these tools, so the prompt
    carries a one-line reminder each instead of Gemma's full tool declarations (~250 vs ~2,000 tokens)."""
    out = []
    for t in tools:
        f = t["function"]
        props, req = f["parameters"].get("properties", {}), set(f["parameters"].get("required", []))
        args = ", ".join(k if k in req else k + "?" for k in props)
        out.append(f"- {f['name']}({args}) — {f['description']}")
    return "\n".join(out)


SYSTEM = (
    "You are the assistant built into Lattice, a spreadsheet app. You work on the user's open workbook with tools; "
    "your changes apply directly and the user can undo each request in one step.\n"
    "- The message starts with a snapshot of the workbook. Read more with read_range or inspect_workbook when you need it.\n"
    "- Prefer formulas over typed results so values stay live, and change only the cells the request is about.\n"
    "- Use the specific tools when they fit; every other Lattice action is execute_command with a command id "
    "(look ids and params up with list_commands). Use only worksheet functions Lattice has (list_functions).\n"
    "- Questions about Lattice itself (features, shortcuts, lattice-cli, MCP, scripting): search lattice_docs.\n"
    "- Questions about the data: read or compute what you need (evaluate_formula) and answer with the numbers.\n"
    "- Finish with one or two plain sentences: what you changed, or the answer. No tool call after that.\n"
    "Tools:\n" + tool_list(TOOLS)
)


def system_message():
    return {"role": "system", "content": SYSTEM}


def context_block(workbook, preview=None):
    """workbook: inspect_workbook result. preview: (sheet, top_left, formulas, values) or None."""
    parts = ["<workbook>", render_workbook(workbook, undo=False)]
    if preview:
        sheet, top_left, formulas, values = preview
        parts.append(render_grid(sheet, top_left, formulas, values))
    parts.append("</workbook>")
    return "\n".join(parts)


def preview_range(workbook):
    """Top-left PREVIEW_ROWS x PREVIEW_COLS of the active sheet's used range."""
    sheets = workbook.get("sheets") or []
    i = workbook.get("activeSheet", 0)
    if not sheets or i >= len(sheets) or not sheets[i].get("usedRange"):
        return None
    used = sheets[i]["usedRange"]
    a, _, b = used.partition(":")
    c0, r0 = split_ref(a) or (1, 1)
    c1, r1 = split_ref(b or a) or (c0, r0)
    c1, r1 = min(c1, c0 + PREVIEW_COLS - 1), min(r1, r0 + PREVIEW_ROWS - 1)
    return sheets[i]["name"], f"{col_letter(c0)}{r0}:{col_letter(c1)}{r1}"


def snapshot(mcp):
    """Context block for the live session behind `mcp` (LatticeMCP or anything with .call)."""
    ok, wb = mcp.call("inspect_workbook", {})
    if not ok:
        return "<workbook>\n(unavailable)\n</workbook>"
    pr = preview_range(wb)
    preview = None
    if pr:
        sheet, rng = pr
        okf, rf = mcp.call("read_range", {"range": rng, "formulas": True})
        okv, rv = mcp.call("read_range", {"range": rng, "formatted": True})
        if okf:
            preview = (sheet, rng.split(":")[0], rf.get("values", []), rv.get("values", []) if okv else [])
    return context_block(wb, preview)


def user_message(context, request):
    return {"role": "user", "content": f"{context}\n\n{request.strip()}"}
