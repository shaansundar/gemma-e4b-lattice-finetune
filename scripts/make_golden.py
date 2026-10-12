"""
make_golden — fixtures that keep the Rust assistant (lattice/crates/assistant) byte-identical to the Python harness the
model is trained on. Each case stores the raw MCP tool results and the observation text the model must see.

Writes <lattice>/crates/assistant/tests/golden/{observe,prompt,parse,docs}.json
Usage: python scripts/make_golden.py --lattice ~/code/Lattice/lattice
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lattice_harness.mcp_client import LatticeMCP
from lattice_harness import backend as B
from lattice_harness.prompt import SYSTEM, TOOLS, context_block, preview_range
from lattice_harness.docs_index import DocsIndex
from evalkit.chat import parse_tool_calls, split_thinking

CALLS = [
    ("inspect_workbook", {}),
    ("get_cell", {"cell": "B4"}), ("get_cell", {"cell": "G5"}), ("get_cell", {"cell": "C11"}), ("get_cell", {"cell": "Z99"}),
    ("evaluate_formula", {"formula": "=AVERAGE(C5:C10)"}), ("evaluate_formula", {"formula": "=1/0"}),
    ("list_commands", {"search": "freeze"}), ("list_commands", {"search": "zzzz"}), ("list_commands", {"search": "border"}),
    ("list_functions", {"search": "lookup"}),
    ("set_cell", {"cell": "K30", "input": "=1+2"}), ("write_range", {"range": "K31", "values": [["a", 1], ["b", "=L31*2"]]}),
    ("format_range", {"range": "B4:I4", "bold": True, "fillColor": "#DDEBF7"}),
    ("execute_command", {"command": "view.freezePanes", "params": {"cell": "C5"}}),
    ("execute_command", {"command": "home.nope"}), ("set_cell", {"input": "5"}),
    ("get_cell", {"cell": "B4"}),  # after formatting: bold + fill
]
READS = [{"range": "B4:I8"}, {}, {"range": "A1:C3"}, {"range": "Sheet2!A1:B2"}, {"range": "B2:Q60"}]
PARSE = [
    "<|tool_call>call:read_range{range:<|\"|>A1:B3<|\"|>,sheet:<|\"|>S<|\"|>}<tool_call|>",
    "<|tool_call>call:set_cell{cell:<|\"|>B2<|\"|>,input:<|\"|>=SUM(A1:A9)<|\"|>}<tool_call|><|tool_call>call:get_cell{cell:<|\"|>B2<|\"|>}<tool_call|>",
    "<|tool_call>call:write_range{range:<|\"|>A1<|\"|>,values:[[<|\"|>x<|\"|>,1,true],[null,2.5,<|\"|>=A1<|\"|>]]}<tool_call|>",
    "<|tool_call>call:execute_command{command:<|\"|>home.bold<|\"|>,params:{range:<|\"|>A1:C1<|\"|>,on:true}}<tool_call|>",
    "<|tool_call>call:sort_range{keys:[<|\"|>C desc<|\"|>,{column:<|\"|>B<|\"|>,order:<|\"|>asc<|\"|>}],header:true}<tool_call|>",
    "<|tool_call>call:broken{range:<|\"|>A1",
    "<|tool_call>call:x{a:}<tool_call|>",
    "no tool call here, just an answer.",
    "<|channel>thought\nI should read first.<channel|><|tool_call>call:inspect_workbook{}<tool_call|>",
    "thought\nhalf a thought with no close",
    "<|tool_call>call:evaluate_formula{formula:\"=SUM(A1:A3)\"}<tool_call|>",
]
QUERIES = ["how do I run a script of commands from the command line", "connect claude code to the running app", "control port",
           "convert xlsx to csv", "picture in a cell", "spanish formulas", "xlsb", "", "zzzz qqqq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", default=os.path.expanduser("~/code/Lattice/lattice"))
    a = ap.parse_args()
    out = os.path.join(a.lattice, "crates/assistant/tests/golden")
    os.makedirs(out, exist_ok=True)

    observe = []
    with LatticeMCP(sample="sales") as mcp:
        hb = B.HarnessBackend(mcp)
        for name, args in CALLS:
            ok, raw = mcp.call(name, args)
            # replay on a fresh session would differ for mutating calls, so record what the renderer saw
            text = hb.run(name, args) if name in ("inspect_workbook", "get_cell", "evaluate_formula", "list_commands", "list_functions") else None
            if text is None:
                text = ("ERROR: " + B.fmt_scalar(__import__("re").sub(r"^(tools/call: )?[a-z_]+: ", "", str(raw)), 300)) if not ok else \
                    ("OK" if raw is None else "OK " + B.minified(raw))
            observe.append({"tool": name, "args": args, "ok": ok, "raw": raw, "text": text})
        for args in READS:
            okf, rf = mcp.call("read_range", {**args, "formulas": True})
            okv, rv = mcp.call("read_range", {**args, "formatted": True})
            observe.append({"tool": "read_range", "args": args, "ok": okf, "raw": rf, "raw_formatted": rv if okv else None,
                            "text": hb.run("read_range", args)})
        ok, wb = mcp.call("inspect_workbook", {})
        pr = preview_range(wb)
        sheet, rng = pr
        okf, rf = mcp.call("read_range", {"range": rng, "formulas": True})
        okv, rv = mcp.call("read_range", {"range": rng, "formatted": True})
        ctx = context_block(wb, (sheet, rng.split(":")[0], rf["values"], rv["values"]))
    risky = [{"tool": n, "args": a_, "risky": B.is_risky(n, a_)} for n, a_ in [
        ("execute_command", {"command": "file.save"}), ("execute_command", {"command": "app.quit"}), ("execute_command", {"command": "window.new"}),
        ("execute_command", {"command": "home.deleteSheet"}), ("execute_command", {"command": "sheet.delete"}), ("execute_command", {"command": "home.bold"}),
        ("save_workbook", {}), ("open_workbook", {"path": "x"}), ("new_workbook", {}), ("set_cell", {"cell": "A1", "input": "1"}),
        ("execute_command", {"command": "fileX.save"}), ("execute_command", {})]]
    json.dump({"observe": observe, "risky": risky}, open(os.path.join(out, "observe.json"), "w"), indent=1, default=str)
    json.dump({"system": SYSTEM, "tools": TOOLS, "context": {"workbook": wb, "preview_range": rng, "formulas": rf["values"],
                                                             "formatted": rv["values"], "text": ctx}},
              open(os.path.join(out, "prompt.json"), "w"), indent=1, default=str)
    json.dump([{"text": t, "calls": parse_tool_calls(t), "thinking": list(split_thinking(t))} for t in PARSE],
              open(os.path.join(out, "parse.json"), "w"), indent=1)
    # The docs change every release (that's the point of looking them up), so the fixture carries the files it was
    # built from and the Rust test checks the chunking + BM25 algorithm on exactly these.
    from lattice_harness.docs_index import DOC_FILES, chunk_markdown
    files = [[os.path.basename(rel), open(os.path.join(a.lattice, rel), encoding="utf-8").read()] for rel in DOC_FILES
             if os.path.exists(os.path.join(a.lattice, rel))]
    D = DocsIndex([c for name, text in files for c in chunk_markdown(name, text)])
    json.dump({"files": files, "chunks": len(D.chunks),
               "queries": [{"q": q, "titles": [t for t, _ in D.search(q)], "text": D.render(q)} for q in QUERIES]},
              open(os.path.join(out, "docs.json"), "w"), indent=1)
    print("wrote golden fixtures to", out)


if __name__ == "__main__":
    main()
