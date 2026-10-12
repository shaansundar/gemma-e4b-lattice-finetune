"""
gen_excelforum — real-world ExcelForum tasks (Spreadsheet-RL train split) re-expressed in Lattice's tool format
(dataset 1 of plan/lattice/ASSISTANT_PLAN.md).

For each task: open input.xlsx in headless Lattice, take the gold formulas from target.xlsx (data/build_srl.convert),
run them through the harness on a varied route (read the context or not, read other referenced sheets, then fill-down /
write_range / per-cell writes), and keep the trajectory only if Lattice's own calculation reproduces every answer cell
of target.xlsx and the untouched input did not already. Dev tasks and near-duplicates of SpreadsheetBench are excluded.

Usage: uv run --with openpyxl python data/lattice/gen_excelforum.py --root ~/data/lattice-train/srl --n 3000 --out /path/lattice_excelforum.jsonl
"""
import argparse, datetime as dt, glob, json, os, random, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from data.build_srl import convert
from data.agent_data import parse_answer_lines, other_sheet_ranges, explicit_formulas, grid_of, task_rng, spreadsheetbench_dec, REF
from data.splits import is_dev
from evalkit.sheets import unxlfn, cells_in
from lattice_harness.mcp_client import LatticeMCP
from lattice_harness.trajectory import Trajectory
from lattice_harness.backend import col_letter, split_ref

EPOCH = dt.datetime(1899, 12, 30)
DISAGREE = []


def to_serial(v):
    if isinstance(v, dt.datetime):
        return (v - EPOCH).total_seconds() / 86400
    if isinstance(v, dt.date):
        return float((v - EPOCH.date()).days)
    if isinstance(v, dt.time):
        return (v.hour * 3600 + v.minute * 60 + v.second) / 86400
    return v


def same(got, gold):
    gold = to_serial(gold)
    if gold in (None, "") and got in (None, ""):
        return True
    if isinstance(gold, bool) or isinstance(got, bool):
        return got == gold
    if isinstance(gold, (int, float)) and isinstance(got, (int, float)):
        return abs(got - gold) <= 1e-6 * max(1.0, abs(gold))
    if isinstance(got, dict):  # engine error value
        return str(got.get("error")) == str(gold)
    return str(got).strip() == str(gold).strip()


def answer_ok(mcp, rec):
    for sh, rng in rec["targets"]:
        ok, res = mcp.call("read_range", {"range": rng, "sheet": sh})
        if not ok:
            return False
        flat = [v for row in res.get("values", []) for v in row]
        cells = cells_in(rng)
        for c, v in zip(cells, flat + [None] * (len(cells) - len(flat))):
            if not same(v, rec["gold"].get(f"{sh}!{c}")):
                return False
    return True


def needed_box(sheet, formulas, rng):
    """(c1, r1, c2, r2) covering same-sheet cell references and the target range (whole-column refs are skipped)."""
    from openpyxl.utils import column_index_from_string
    cs, rs = [], []
    for f in formulas:
        for m in REF.finditer(f):
            if (m.group(1) or m.group(2)) not in (None, sheet):
                continue
            cs += [column_index_from_string(m.group(3))] + ([column_index_from_string(m.group(5))] if m.group(5) else [])
            rs += [int(m.group(4))] + ([int(m.group(6))] if m.group(6) else [])
    for c in (cells_in(rng)[0], cells_in(rng)[-1]):
        cc, rr = split_ref(c)
        cs.append(cc)
        rs.append(rr)
    return min(cs), max(1, min(rs) - 1), max(cs), max(rs)


def read_if_needed(mcp, sheet, formulas, rng, r_):
    """A read_range call when the needed cells fall outside the snapshot preview (or occasionally anyway)."""
    from lattice_harness.prompt import preview_range
    c1, r1, c2, r2 = needed_box(sheet, formulas, rng)
    ok, w = mcp.call("inspect_workbook", {})
    pr = preview_range(w) if ok else None
    covered = False
    if pr and pr[0] == sheet:
        a, b = pr[1].split(":")
        (pc1, pr1), (pc2, pr2) = split_ref(a), split_ref(b)
        covered = pc1 <= c1 and pr1 <= r1 and c2 <= pc2 and r2 <= pr2
    if covered and r_.random() > 0.1:
        return None
    c2, r2 = min(c2, c1 + 14), min(r2, r1 + 39)
    return ("read_range", {"range": f"{col_letter(c1)}{r1}:{col_letter(c2)}{r2}", "sheet": sheet})


def build(args):
    DISAGREE.clear()
    row, why = _build(args)
    return row, why, list(DISAGREE)


def _build(args):
    rec, root, seed = args
    rng = random.Random(seed)
    path = os.path.join(root, rec["input_path"])
    try:
        with LatticeMCP(path=path, timeout=60) as mcp:
            if answer_ok(mcp, rec):
                return None, "noop_passes"
            r_ = task_rng(rec["id"], "lattice")
            formulas, fills = parse_answer_lines(rec["answer"])
            loc = ", ".join(f"'{s}'!{r}" for s, r in rec["targets"])
            request = f"{rec['instruction'].strip()[:3000]}\n\nPut the result in {loc}."
            t = Trajectory(mcp, None, request)
            for sheet, rng_ in rec["targets"]:
                cells = cells_in(rng_)
                mine = {c: unxlfn(f) for c, f in formulas.items() if c in cells}
                if not mine:
                    return None, "no_formula"
                reads = []
                rd = read_if_needed(mcp, sheet, list(mine.values()), rng_, r_)
                if rd:
                    reads.append(rd)
                for osh, orng in other_sheet_ranges_lattice(mcp, sheet, list(mine.values())):
                    reads.append(("read_range", {"range": orng, "sheet": osh}))
                if reads:
                    t.turn(reads)
                fill_srcs = {s: fr for s, fr in fills.items() if s in mine}
                explicit = explicit_formulas(cells, mine, fill_srcs) if len(cells) <= 30 else None
                styles = []
                if fill_srcs and len(cells) > 1:
                    styles.append("fill")
                if explicit and len(cells) > 1:
                    styles.append("range")
                if explicit and len(cells) <= 6:
                    styles.append("cells")
                style = r_.choice(styles) if styles else "given"
                q = (lambda c: f"'{sheet}'!{c}") if sheet != active_sheet(mcp) else (lambda c: c)
                if style == "range":
                    t.call("write_range", range=q(cells[0]), values=grid_of(rng_, explicit))
                elif style == "cells":
                    t.turn([("set_cell", {"cell": q(c), "input": explicit[c]}) for c in cells])
                else:
                    t.turn([("set_cell", {"cell": q(c), "input": f}) for c, f in mine.items()])
                    for src, fr in fill_srcs.items():
                        a, b = fr.split(":")
                        cmd = "edit.fillDown" if split_ref(a)[0] == split_ref(b)[0] else "edit.fillRight" if split_ref(a)[1] == split_ref(b)[1] else None
                        if cmd is None:
                            return None, "2d_fill"
                        p = {"range": fr}
                        if sheet != active_sheet(mcp):
                            p["sheet"] = sheet
                        t.call("execute_command", command=cmd, params=p)
            if t.failed:
                return None, "call_failed"
            if not answer_ok(mcp, rec):
                got = {}
                for sh, rr in rec["targets"]:
                    ok, res = mcp.call("read_range", {"range": rr, "sheet": sh})
                    got[f"{sh}!{rr}"] = res.get("values") if ok else res
                DISAGREE.append({"task": rec["id"], "formulas": formulas, "expected": {k: str(v) for k, v in list(rec["gold"].items())[:6]},
                                 "lattice": got})
                return None, "lattice_disagrees"
            first = next(iter(formulas))
            n_cells = sum(len(cells_in(r)) for _, r in rec["targets"])
            distinct = list(dict.fromkeys(unxlfn(f) for f in formulas.values()))
            if fills or len(distinct) == 1:
                msg = f"Done — {loc} now {'holds' if n_cells == 1 else 'hold'} {distinct[0]}" + (f", filled from {first}" if fills and n_cells > 1 else "") + "."
            else:
                msg = f"Done — wrote {n_cells} formulas in {loc}, e.g. {first}: {distinct[0]}" + \
                      (f" and {list(formulas)[1]}: {distinct[1]}" if len(distinct) > 1 else "") + "."
            t.answer(msg)
            return t.row(source="lattice_excelforum", task_id=rec["id"]), "ok"
    except Exception as e:
        return None, f"exception:{type(e).__name__}"
    finally:
        pass


_ACTIVE = {}


def active_sheet(mcp):
    if id(mcp) not in _ACTIVE:
        ok, w = mcp.call("inspect_workbook", {})
        s = (w.get("sheets") or [{}])[w.get("activeSheet", 0)] if ok else {}
        _ACTIVE[id(mcp)] = s.get("name")
    return _ACTIVE[id(mcp)]


def other_sheet_ranges_lattice(mcp, sheet, formulas):
    class Env:  # adapter so agent_data.other_sheet_ranges can resolve names against Lattice's sheet list
        pass
    ok, w = mcp.call("inspect_workbook", {})
    names = [s.get("name") for s in (w.get("sheets") or [])] if ok else []
    env = Env()
    env.wb = type("WB", (), {"sheetnames": names})()
    try:
        return other_sheet_ranges(env, sheet, formulas)
    except Exception:
        return []


def records(root, n, seed, dev=False):
    dec = spreadsheetbench_dec(root)
    dirs = sorted(glob.glob(os.path.join(root, "excelforum/*/*")))
    random.Random(seed).shuffle(dirs)
    out = []
    for d in dirs:
        tid = os.path.relpath(d, root)
        if is_dev(tid) != dev:
            continue
        try:
            rec = convert(d, root)
        except Exception:
            rec = None
        if rec and isinstance(rec.get("instruction"), str) and not dec.hit(rec["instruction"]):
            out.append(rec)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/data/lattice-train/srl"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--disagree-out", default="")
    ap.add_argument("--dev", action="store_true", help="dev split only (held-out eval tasks)")
    a = ap.parse_args()
    recs = records(a.root, a.n, a.seed, dev=a.dev)
    print(f"{len(recs)} candidate tasks", flush=True)
    stats, rows = Counter(), []
    with ProcessPoolExecutor(a.workers) as ex:
        disagree = []
        for row, why, dis in ex.map(build, [(r, a.root, f"{a.seed}-{r['id']}") for r in recs], chunksize=8):
            stats[why] += 1
            disagree += dis
            if row:
                rows.append(row)
    if a.disagree_out:
        with open(a.disagree_out, "w") as f:
            for d in disagree:
                f.write(json.dumps(d, default=str) + "\n")
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"kept {len(rows)}/{len(recs)}; {dict(stats)} -> {a.out}")


if __name__ == "__main__":
    main()
