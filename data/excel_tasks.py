"""
excel_tasks (v2) — verifiable synthetic Excel tasks for SFT and benchmarking.

Every task has a random table, a question, a gold formula and a gold value computed in Python, so answers are
checked by recalculating the model's formula in LibreOffice, not by string match.

v2 changes vs v1: ~45 formula families (financial, date, text, lookup, statistics, logical, rounding, array),
3-4 phrasings per family, random sheet names/headers, tables anchored away from A1 and distractor columns, so the
model can't overfit one template. HELDOUT_FAMILIES never appear in training (rotated vs v1: PMT is now trained).
Code families: openpyxl scripts checked by executing them and recalculating the saved workbook.

Usage:
  python data/excel_tasks.py --split train --n-formula 1400 --n-code 300 --out /content/v2/data/excel_train.jsonl
  python data/excel_tasks.py --split bench --per-family 6 --out .../bench_excel_v2.jsonl
"""
import argparse, datetime, json, math, random

SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
REGIONS = ["East", "West", "North", "South", "Central"]
PRODUCTS = ["Widget", "Gadget", "Bolt", "Panel", "Sensor", "Cable", "Valve", "Filter"]
FIRST = ["Asha", "Ben", "Chen", "Dana", "Eli", "Fatima", "Gita", "Hugo", "Ivan", "Jia", "Kofi", "Lena", "Mia", "Nikhil"]
LAST = ["Rao", "Smith", "Wong", "Garcia", "Okafor", "Novak", "Silva", "Kim", "Patel", "Haddad", "Iyer", "Brown"]
SHEETS = ["Data", "Sales", "Sheet1", "Report", "Q3 Numbers", "Inputs", "Ledger", "Model"]
OUTPUT_PATH = "OUTPUT_PATH"


def col_letter(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


class Table:
    """A table placed at (r0, c0) with header names; gives A1 ranges for columns."""

    def __init__(self, rng, header, rows, offset=True):
        self.header, self.rows = header, rows
        self.r0 = rng.choice([1, 1, 2, 3]) if offset else 1
        self.c0 = rng.choice([1, 1, 1, 2]) if offset else 1

    def col(self, name):
        return col_letter(self.c0 + self.header.index(name))

    def rng(self, name, absolute=False):
        c = self.col(name)
        a, b = self.r0 + 1, self.r0 + len(self.rows)
        return f"${c}${a}:${c}${b}" if absolute else f"{c}{a}:{c}{b}"

    def cell(self, name, i):  # i = 0-based data row
        return f"{self.col(name)}{self.r0 + 1 + i}"

    def free_cell(self, k=0):  # an empty cell to the right of the table, header row + 1 + k
        return f"{col_letter(self.c0 + len(self.header) + 1)}{self.r0 + 1 + k}"


def render(sheet, t, extra=None):
    ncol = len(t.header)
    cols = [col_letter(t.c0 + j) for j in range(ncol)]
    lines = [f"Sheet '{sheet}' (table header in row {t.r0}, columns {cols[0]}:{cols[-1]}):",
             "| row | " + " | ".join(cols) + " |", f"| {t.r0} | " + " | ".join(t.header) + " |"]
    for k, row in enumerate(t.rows):
        lines.append(f"| {t.r0 + 1 + k} | " + " | ".join("" if v is None else str(v) for v in row) + " |")
    for cell, (label, value) in (extra or {}).items():
        lines.append(f"{cell}: {label} = {value}")
    return "\n".join(lines)


def sales(rng, n, extra_cols=True):
    header = ["Region", "Product", "Units", "Price"]
    rows = [[rng.choice(REGIONS), rng.choice(PRODUCTS), rng.randint(1, 60), round(rng.uniform(2, 90), 2)] for _ in range(n)]
    if extra_cols and rng.random() < 0.5:  # distractor column
        header.append("Rep")
        for r in rows:
            r.append(rng.choice(FIRST))
    return Table(rng, header, rows)


def pick(rng, *phrasings):
    return rng.choice(phrasings)


# Each family returns (table, extra, question, target, gold_formula, gold_value). `extra`: {cell: (label, value)}.

def f_sumif(rng):
    t = sales(rng, rng.randint(10, 18)); reg = rng.choice(REGIONS)
    q = pick(rng, f'Total Units for Region "{reg}".', f'How many units were sold in the {reg} region in total?', f'Sum of Units where Region = {reg}.')
    return t, {}, q, t.free_cell(), f'=SUMIFS({t.rng("Units")},{t.rng("Region")},"{reg}")', sum(r[2] for r in t.rows if r[0] == reg)

def f_sumifs2(rng):
    t = sales(rng, rng.randint(12, 20)); reg, prod = rng.choice(REGIONS), rng.choice(PRODUCTS)
    q = pick(rng, f'Total Units where Region is "{reg}" and Product is "{prod}".', f'Units of {prod} sold in {reg}.', f'Sum Units for {prod} in the {reg} region.')
    return t, {}, q, t.free_cell(), f'=SUMIFS({t.rng("Units")},{t.rng("Region")},"{reg}",{t.rng("Product")},"{prod}")', sum(r[2] for r in t.rows if r[0] == reg and r[1] == prod)

def f_countifs(rng):
    t = sales(rng, rng.randint(10, 18)); th = rng.choice([10, 20, 30, 40])
    q = pick(rng, f"Count of rows with Units greater than {th}.", f"How many orders had more than {th} units?", f"Number of rows where Units > {th}.")
    return t, {}, q, t.free_cell(), f'=COUNTIFS({t.rng("Units")},">{th}")', sum(1 for r in t.rows if r[2] > th)

def f_countif_text(rng):
    t = sales(rng, rng.randint(10, 18)); prod = rng.choice(sorted({r[1] for r in t.rows}))
    q = pick(rng, f'How many rows are for Product "{prod}"?', f'Count the {prod} orders.')
    return t, {}, q, t.free_cell(), f'=COUNTIF({t.rng("Product")},"{prod}")', sum(1 for r in t.rows if r[1] == prod)

def f_averageifs(rng):
    t = sales(rng, rng.randint(10, 18)); reg = rng.choice(sorted({r[0] for r in t.rows}))
    vals = [r[3] for r in t.rows if r[0] == reg]
    q = pick(rng, f'Average Price for Region "{reg}".', f'Mean price of orders in {reg}.')
    return t, {}, q, t.free_cell(), f'=AVERAGEIFS({t.rng("Price")},{t.rng("Region")},"{reg}")', sum(vals) / len(vals)

def f_maxifs(rng):
    t = sales(rng, rng.randint(10, 18)); prod = rng.choice(sorted({r[1] for r in t.rows}))
    q = pick(rng, f'Highest Price among rows where Product is "{prod}".', f'Maximum price paid for {prod}.')
    return t, {}, q, t.free_cell(), f'=MAXIFS({t.rng("Price")},{t.rng("Product")},"{prod}")', max(r[3] for r in t.rows if r[1] == prod)

def f_minifs(rng):
    t = sales(rng, rng.randint(10, 18)); reg = rng.choice(sorted({r[0] for r in t.rows}))
    q = pick(rng, f'Smallest Units value for Region "{reg}".', f'Minimum units in a single {reg} order.')
    return t, {}, q, t.free_cell(), f'=MINIFS({t.rng("Units")},{t.rng("Region")},"{reg}")', min(r[2] for r in t.rows if r[0] == reg)

def _sku_table(rng, n, cols=("SKU", "Product", "Cost")):
    ids = rng.sample(range(1000, 9999), n)
    rows = [[f"SKU{i}", rng.choice(PRODUCTS), round(rng.uniform(1, 500), 2)] for i in ids]
    return Table(rng, list(cols), rows)

def f_index_match(rng):
    t = _sku_table(rng, rng.randint(8, 14)); k = rng.choice(t.rows)
    key = t.free_cell(); ans = t.free_cell(1)
    q = pick(rng, f"Return the Cost for the SKU typed in {key} (currently {k[0]}).", f"Look up the Cost of the SKU in {key} ({k[0]}) with an exact match.")
    return t, {key: ("Lookup SKU", k[0])}, q, ans, f'=INDEX({t.rng("Cost")},MATCH({key},{t.rng("SKU")},0))', k[2]

def f_vlookup(rng):
    ids = rng.sample(range(100, 999), rng.randint(8, 14))
    t = Table(rng, ["EmpID", "Name", "Salary"], [[f"E{i}", f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.randint(30000, 150000)] for i in ids])
    k = rng.choice(t.rows); key = t.free_cell(); ans = t.free_cell(1)
    first, last = f"{t.col('EmpID')}{t.r0 + 1}", f"{t.col('Salary')}{t.r0 + len(t.rows)}"
    q = pick(rng, f"Return the Salary for the EmpID in {key} (currently {k[0]}) using an exact-match lookup.", f"Find the salary of employee {k[0]} (ID in {key}).")
    return t, {key: ("Lookup EmpID", k[0])}, q, ans, f"=VLOOKUP({key},{first}:{last},3,FALSE)", k[2]

def f_iferror(rng):
    t = _sku_table(rng, rng.randint(8, 12), ("SKU", "Product", "Cost"))
    have = {r[0] for r in t.rows}
    missing = next(f"SKU{i}" for i in rng.sample(range(1000, 9999), 50) if f"SKU{i}" not in have)
    key = t.free_cell(); ans = t.free_cell(1)
    q = f'Look up the Cost for the SKU in {key} (currently {missing}); if it is not found, return the text "Not found".'
    return t, {key: ("Lookup SKU", missing)}, q, ans, f'=IFERROR(INDEX({t.rng("Cost")},MATCH({key},{t.rng("SKU")},0)),"Not found")', "Not found"

def f_approx_lookup(rng):
    brackets = [[0, 0.0], [10000, 0.1], [40000, 0.2], [90000, 0.3], [160000, 0.35]]
    t = Table(rng, ["Threshold", "Rate"], brackets, offset=False)
    inc = rng.randint(1000, 200000); key = "E2"; ans = "E3"
    rate = max(r[1] for r in brackets if r[0] <= inc)
    q = pick(rng, f"The table is a tax bracket schedule sorted by Threshold. Return the Rate that applies to the income in {key} ({inc}) using an approximate-match lookup.",
             f"Find the bracket rate for income {inc} (in {key}).")
    return t, {key: ("Income", inc)}, q, ans, f"=VLOOKUP({key},A2:B6,2,TRUE)", rate

def f_wavg(rng):
    t = sales(rng, rng.randint(8, 14), extra_cols=False)
    v = sum(r[2] * r[3] for r in t.rows) / sum(r[2] for r in t.rows)
    q = pick(rng, "Units-weighted average Price.", "Average price weighted by Units.")
    return t, {}, q, t.free_cell(), f'=SUMPRODUCT({t.rng("Units")},{t.rng("Price")})/SUM({t.rng("Units")})', v

def f_sumproduct_multi(rng):
    t = sales(rng, rng.randint(10, 16), extra_cols=False); reg = rng.choice(REGIONS)
    v = sum(r[2] * r[3] for r in t.rows if r[0] == reg)
    q = pick(rng, f'Total revenue (Units*Price) for Region "{reg}" in a single formula.', f"Revenue from {reg} (sum of Units times Price).")
    return t, {}, q, t.free_cell(), f'=SUMPRODUCT(({t.rng("Region")}="{reg}")*{t.rng("Units")}*{t.rng("Price")})', v

def f_pct_change(rng):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: rng.randint(6, 12)]
    t = Table(rng, ["Month", "Revenue"], [[m, rng.randint(5000, 50000)] for m in months])
    a_, b_ = t.cell("Revenue", 0), t.cell("Revenue", len(months) - 1)
    q = pick(rng, f"Percent change in Revenue from {months[0]} to {months[-1]}, as a fraction (0.25 means 25%).", f"Growth from {months[0]} to {months[-1]} as a decimal fraction.")
    return t, {}, q, t.free_cell(), f"=({b_}-{a_})/{a_}", (t.rows[-1][1] - t.rows[0][1]) / t.rows[0][1]

def f_if_tier(rng):
    t = Table(rng, ["Rep", "Sales"], [[rng.choice(FIRST), rng.randint(200, 3000)] for _ in range(rng.randint(5, 9))])
    i = rng.randrange(len(t.rows)); s = t.cell("Sales", i); sales_v = t.rows[i][1]
    tgt = f"{col_letter(t.c0 + 2)}{t.r0 + 1 + i}"
    q = pick(rng, f"Commission for the rep in row {t.r0 + 1 + i}: 10% of Sales if Sales > 1000, otherwise 5%.", f"Compute commission in {tgt}: 10% above 1000 sales, else 5%.")
    return t, {}, q, tgt, f"=IF({s}>1000,{s}*0.1,{s}*0.05)", sales_v * 0.1 if sales_v > 1000 else sales_v * 0.05

def f_ifs(rng):
    t = Table(rng, ["Student", "Score"], [[rng.choice(FIRST), rng.randint(35, 100)] for _ in range(rng.randint(5, 9))])
    i = rng.randrange(len(t.rows)); s = t.cell("Score", i); v = t.rows[i][1]
    tgt = f"{col_letter(t.c0 + 2)}{t.r0 + 1 + i}"
    grade = "A" if v >= 90 else "B" if v >= 75 else "C" if v >= 60 else "F"
    q = f"Grade for the score in {s}: A if >= 90, B if >= 75, C if >= 60, otherwise F."
    return t, {}, q, tgt, f'=IF({s}>=90,"A",IF({s}>=75,"B",IF({s}>=60,"C","F")))', grade

def f_and_or(rng):
    t = sales(rng, rng.randint(6, 10), extra_cols=False); i = rng.randrange(len(t.rows))
    u, p = t.cell("Units", i), t.cell("Price", i); row = t.rows[i]
    tgt = f"{col_letter(t.c0 + 4)}{t.r0 + 1 + i}"
    flag = "Yes" if (row[2] > 20 and row[3] > 40) else "No"
    q = f'In {tgt}, return "Yes" if both Units > 20 and Price > 40 for that row, otherwise "No".'
    return t, {}, q, tgt, f'=IF(AND({u}>20,{p}>40),"Yes","No")', flag

def f_round_avg(rng):
    t = Table(rng, ["Quarter", "Score"], [[f"Q{i % 4 + 1}-{2020 + i // 4}", round(rng.uniform(10, 999), 3)] for i in range(rng.randint(6, 12))])
    v = round(sum(r[1] for r in t.rows) / len(t.rows) + 1e-12, 2)
    q = pick(rng, "Average Score rounded to 2 decimal places.", "Mean score, rounded to two decimals.")
    return t, {}, q, t.free_cell(), f'=ROUND(AVERAGE({t.rng("Score")}),2)', v

def f_roundup(rng):
    t = Table(rng, ["Item", "Hours"], [[f"Task {k}", round(rng.uniform(0.2, 9.9), 2)] for k in range(rng.randint(5, 9))])
    tot = sum(r[1] for r in t.rows)
    q = "Total Hours rounded UP to the next whole hour (for billing)."
    return t, {}, q, t.free_cell(), f'=ROUNDUP(SUM({t.rng("Hours")}),0)', math.ceil(round(tot, 9))

def f_median(rng):
    t = sales(rng, rng.randint(7, 15), extra_cols=False)
    xs = sorted(r[2] for r in t.rows); n = len(xs)
    v = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    return t, {}, "Median of Units.", t.free_cell(), f'=MEDIAN({t.rng("Units")})', v

def f_stdev(rng):
    t = sales(rng, rng.randint(7, 15), extra_cols=False)
    xs = [r[3] for r in t.rows]; m = sum(xs) / len(xs)
    v = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    q = pick(rng, "Sample standard deviation of Price.", "Standard deviation (sample) of the Price column.")
    return t, {}, q, t.free_cell(), f'=STDEV.S({t.rng("Price")})', v

def f_large_k(rng):
    t = sales(rng, rng.randint(10, 16), extra_cols=False); k = rng.choice([2, 3])
    q = f"The {['', '', 'second', 'third'][k]}-largest Units value."
    return t, {}, q, t.free_cell(), f'=LARGE({t.rng("Units")},{k})', sorted((r[2] for r in t.rows), reverse=True)[k - 1]

def f_rank(rng):
    t = Table(rng, ["Rep", "Sales"], [[n, v] for n, v in zip(rng.sample(FIRST, 8), rng.sample(range(100, 5000), 8))])
    i = rng.randrange(len(t.rows)); tgt = f"{col_letter(t.c0 + 2)}{t.r0 + 1 + i}"
    v = 1 + sum(1 for r in t.rows if r[1] > t.rows[i][1])
    q = f"Rank (1 = highest) of the Sales value in {t.cell('Sales', i)} among all Sales."
    return t, {}, q, tgt, f'=RANK.EQ({t.cell("Sales", i)},{t.rng("Sales", absolute=True)},0)', v

def _money_inputs(rng, items):
    rows = [[k, v] for k, v in items]
    return Table(rng, ["Item", "Value"], rows, offset=False)

def f_pmt(rng):
    p, rate, yrs = rng.choice([150000, 250000, 320000, 480000]), rng.choice([0.045, 0.05, 0.06, 0.072]), rng.choice([15, 20, 30])
    t = _money_inputs(rng, [("Principal", p), ("Annual rate", rate), ("Years", yrs)])
    r, k = rate / 12, yrs * 12
    q = pick(rng, "Monthly loan payment as a positive number (monthly compounding).", "What is the monthly repayment (positive) on this loan?")
    return t, {}, q, "B5", "=PMT(B3/12,B4*12,-B2)", p * r / (1 - (1 + r) ** -k)

def f_fv(rng):
    pmt, rate, yrs = rng.choice([200, 500, 750, 1000]), rng.choice([0.04, 0.05, 0.07]), rng.choice([10, 20, 25])
    t = _money_inputs(rng, [("Monthly deposit", pmt), ("Annual rate", rate), ("Years", yrs)])
    r, n = rate / 12, yrs * 12
    q = "Future value of the monthly deposits (end of month), as a positive number."
    return t, {}, q, "B5", "=FV(B3/12,B4*12,-B2)", pmt * ((1 + r) ** n - 1) / r

def f_pv(rng):
    pmt, rate, yrs = rng.choice([1000, 1500, 2500]), rng.choice([0.05, 0.06, 0.08]), rng.choice([5, 10, 15])
    t = _money_inputs(rng, [("Annual payment", pmt), ("Discount rate", rate), ("Years", yrs)])
    q = "Present value of the annual payments (end of year), as a positive number."
    return t, {}, q, "B5", "=PV(B3,B4,-B2)", pmt * (1 - (1 + rate) ** -yrs) / rate

def f_npv(rng):
    rate = rng.choice([0.08, 0.1, 0.12]); flows = [rng.randint(2000, 9000) for _ in range(rng.randint(4, 6))]
    t = Table(rng, ["Year", "Cash flow"], [[k + 1, f] for k, f in enumerate(flows)], offset=False)
    key = "E2"; inv = rng.choice([10000, 15000, 20000])
    v = sum(f / (1 + rate) ** (k + 1) for k, f in enumerate(flows)) - inv
    q = f"NPV of the cash flows (years 1..{len(flows)}) at the discount rate in {key}, minus the upfront investment in E3."
    return t, {key: ("Discount rate", rate), "E3": ("Investment", inv)}, q, "E4", f"=NPV(E2,B2:B{len(flows) + 1})-E3", v

def f_irr(rng):
    inv = -rng.choice([10000, 20000, 30000]); flows = [inv] + [rng.randint(3000, 12000) for _ in range(rng.randint(4, 6))]
    t = Table(rng, ["Year", "Cash flow"], [[k, f] for k, f in enumerate(flows)], offset=False)
    lo, hi = -0.99, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        npv = sum(f / (1 + mid) ** k for k, f in enumerate(flows))
        lo, hi = (mid, hi) if npv > 0 else (lo, mid)
    return t, {}, "Internal rate of return of the cash flows (year 0 is the investment).", "D2", f"=IRR(B2:B{len(flows) + 1})", (lo + hi) / 2

def f_nper(rng):
    p, rate, pay = rng.choice([5000, 12000, 20000]), rng.choice([0.06, 0.09, 0.12]), rng.choice([250, 400, 600])
    t = _money_inputs(rng, [("Balance", p), ("Annual rate", rate), ("Monthly payment", pay)])
    r = rate / 12
    v = -math.log(1 - r * p / pay) / math.log(1 + r)
    return t, {}, "How many monthly payments are needed to pay off the balance?", "B5", "=NPER(B3/12,-B4,B2)", v

def _date_table(rng, n):
    start = datetime.date(2024, 1, 1)
    rows = sorted([[start + datetime.timedelta(days=rng.randint(0, 300)), rng.randint(50, 900)] for _ in range(n)])
    return Table(rng, ["Date", "Amount"], rows)

def f_month_sum(rng):
    t = _date_table(rng, rng.randint(12, 20)); m = rng.choice(sorted({r[0].month for r in t.rows}))
    name = datetime.date(2024, m, 1).strftime("%B")
    q = pick(rng, f"Total Amount for dates in {name} 2024.", f"Sum of Amount for {name} 2024.")
    return t, {}, q, t.free_cell(), f'=SUMPRODUCT((MONTH({t.rng("Date")})={m})*(YEAR({t.rng("Date")})=2024)*{t.rng("Amount")})', sum(r[1] for r in t.rows if r[0].month == m)

def f_sumifs_dates(rng):
    t = _date_table(rng, rng.randint(12, 20)); d1 = datetime.date(2024, rng.randint(1, 5), 1); d2 = datetime.date(2024, rng.randint(6, 10), 28)
    ka, kb = t.free_cell(), t.free_cell(1)
    v = sum(r[1] for r in t.rows if d1 <= r[0] <= d2)
    q = f"Total Amount for dates from the start date in {ka} to the end date in {kb} (inclusive)."
    return t, {ka: ("Start", d1.isoformat()), kb: ("End", d2.isoformat())}, q, t.free_cell(2), f'=SUMIFS({t.rng("Amount")},{t.rng("Date")},">="&{ka},{t.rng("Date")},"<="&{kb})', v

def f_eomonth(rng):
    d = datetime.date(2024, rng.randint(1, 12), rng.randint(1, 28))
    t = Table(rng, ["Invoice", "Date"], [["INV-1", d]], offset=False)
    nxt = datetime.date(d.year + (d.month // 12), d.month % 12 + 1, 1)
    eom = nxt - datetime.timedelta(days=1)
    return t, {}, "Last day of the month of the invoice date in B2 (as a date).", "C2", "=EOMONTH(B2,0)", eom.isoformat()

def f_datedif_days(rng):
    a_ = datetime.date(2023, rng.randint(1, 12), rng.randint(1, 28)); b_ = a_ + datetime.timedelta(days=rng.randint(10, 900))
    t = Table(rng, ["Start", "End"], [[a_, b_]], offset=False)
    return t, {}, "Number of days between the Start date in A2 and the End date in B2.", "C2", "=B2-A2", (b_ - a_).days

def f_year_count(rng):
    t = _date_table(rng, rng.randint(10, 18)); q_ = rng.choice([1, 2, 3])
    v = sum(1 for r in t.rows if (r[0].month - 1) // 3 + 1 == q_)
    return t, {}, f"How many rows have a Date in quarter Q{q_} of 2024?", t.free_cell(), f'=SUMPRODUCT((ROUNDUP(MONTH({t.rng("Date")})/3,0)={q_})*1)', v

def _names(rng, n):
    return Table(rng, ["Full name"], [[f"{rng.choice(FIRST)} {rng.choice(LAST)}"] for _ in range(n)])

def f_first_name(rng):
    t = _names(rng, rng.randint(5, 9)); i = rng.randrange(len(t.rows)); c = t.cell("Full name", i)
    tgt = f"{col_letter(t.c0 + 1)}{t.r0 + 1 + i}"
    return t, {}, f"Extract the first name (text before the space) from {c}.", tgt, f'=LEFT({c},FIND(" ",{c})-1)', t.rows[i][0].split(" ")[0]

def f_last_name(rng):
    t = _names(rng, rng.randint(5, 9)); i = rng.randrange(len(t.rows)); c = t.cell("Full name", i)
    tgt = f"{col_letter(t.c0 + 1)}{t.r0 + 1 + i}"
    return t, {}, f"Extract the last name (text after the space) from {c}.", tgt, f'=MID({c},FIND(" ",{c})+1,100)', t.rows[i][0].split(" ")[1]

def f_upper_concat(rng):
    t = Table(rng, ["First", "Last"], [[rng.choice(FIRST), rng.choice(LAST)] for _ in range(rng.randint(4, 8))])
    i = rng.randrange(len(t.rows)); a_, b_ = t.cell("First", i), t.cell("Last", i)
    tgt = f"{col_letter(t.c0 + 2)}{t.r0 + 1 + i}"
    return t, {}, f'Build "LAST, First" (last name in capitals) from {a_} and {b_}.', tgt, f'=UPPER({b_})&", "&{a_}', f"{t.rows[i][1].upper()}, {t.rows[i][0]}"

def f_substitute(rng):
    codes = [f"{rng.choice(['AB', 'CD', 'XY'])}-{rng.randint(100, 999)}-{rng.choice(['US', 'EU'])}" for _ in range(rng.randint(4, 7))]
    t = Table(rng, ["Code"], [[c] for c in codes]); i = rng.randrange(len(codes)); c = t.cell("Code", i)
    tgt = f"{col_letter(t.c0 + 1)}{t.r0 + 1 + i}"
    return t, {}, f"Remove all hyphens from the code in {c}.", tgt, f'=SUBSTITUTE({c},"-","")', codes[i].replace("-", "")

def f_len_trim(rng):
    words = [rng.choice(["  alpha beta ", " gamma  ", "delta  epsilon", "  zeta"]) for _ in range(rng.randint(4, 6))]
    t = Table(rng, ["Text"], [[w] for w in words]); i = rng.randrange(len(words)); c = t.cell("Text", i)
    tgt = f"{col_letter(t.c0 + 1)}{t.r0 + 1 + i}"
    v = len(" ".join(words[i].split()))
    return t, {}, f"Length of the text in {c} after removing leading, trailing and repeated spaces.", tgt, f"=LEN(TRIM({c}))", v

def f_choose(rng):
    t = Table(rng, ["Order", "Priority"], [[f"O{k}", rng.randint(1, 3)] for k in range(rng.randint(4, 8))])
    i = rng.randrange(len(t.rows)); c = t.cell("Priority", i)
    tgt = f"{col_letter(t.c0 + 2)}{t.r0 + 1 + i}"
    lab = ["High", "Medium", "Low"][t.rows[i][1] - 1]
    return t, {}, f'Label for the Priority in {c}: 1 = "High", 2 = "Medium", 3 = "Low".', tgt, f'=CHOOSE({c},"High","Medium","Low")', lab

def f_xlookup(rng):
    t = _sku_table(rng, rng.randint(8, 12)); k = rng.choice(t.rows); key = t.free_cell(); ans = t.free_cell(1)
    q = f"(Modern Excel) Use XLOOKUP to return the Cost for the SKU in {key} ({k[0]}), or \"Missing\" if absent."
    return t, {key: ("Lookup SKU", k[0])}, q, ans, f'=XLOOKUP({key},{t.rng("SKU")},{t.rng("Cost")},"Missing")', k[2]

def f_countblank(rng):
    vals = [rng.choice([rng.randint(1, 50), None]) for _ in range(rng.randint(8, 14))]
    t = Table(rng, ["Week", "Visits"], [[k + 1, v] for k, v in enumerate(vals)])
    return t, {}, "How many weeks have no Visits recorded (blank cells)?", t.free_cell(), f'=COUNTBLANK({t.rng("Visits")})', sum(v is None for v in vals)

# held-out (benchmark only) — rotated vs v1

def f_xnpv(rng):
    rate = rng.choice([0.08, 0.1]); d0 = datetime.date(2024, 1, 1)
    dates = [d0] + sorted(d0 + datetime.timedelta(days=rng.randint(60, 1200)) for _ in range(3))
    flows = [-rng.choice([5000, 8000])] + [rng.randint(1500, 5000) for _ in range(3)]
    t = Table(rng, ["Date", "Cash flow"], [[d, f] for d, f in zip(dates, flows)], offset=False)
    v = sum(f / (1 + rate) ** ((d - d0).days / 365) for d, f in zip(dates, flows))
    return t, {"E2": ("Rate", rate)}, "Net present value of the dated cash flows at the rate in E2 (irregular dates).", "E3", "=XNPV(E2,B2:B5,A2:A5)", v

def f_networkdays(rng):
    a_ = datetime.date(2024, rng.randint(1, 10), rng.randint(1, 28)); b_ = a_ + datetime.timedelta(days=rng.randint(10, 60))
    t = Table(rng, ["Start", "End"], [[a_, b_]], offset=False)
    v = sum(1 for k in range((b_ - a_).days + 1) if (a_ + datetime.timedelta(days=k)).weekday() < 5)
    return t, {}, "Number of working days (Mon-Fri) from Start (A2) to End (B2), inclusive.", "C2", "=NETWORKDAYS(A2,B2)", v

def f_two_way(rng):
    regs, prods = rng.sample(REGIONS, 4), rng.sample(PRODUCTS, 4)
    rows = [[r] + [rng.randint(10, 999) for _ in prods] for r in regs]
    t = Table(rng, ["Region"] + prods, rows, offset=False)
    rr, pp = rng.choice(regs), rng.choice(prods)
    v = rows[regs.index(rr)][1 + prods.index(pp)]
    return (t, {"H2": ("Region", rr), "H3": ("Product", pp)}, "Return the value at the intersection of the Region in H2 and the Product in H3.",
            "H4", "=INDEX(B2:E5,MATCH(H2,A2:A5,0),MATCH(H3,B1:E1,0))", v)

def f_textjoin(rng):
    t = sales(rng, rng.randint(5, 8), extra_cols=False)
    q = pick(rng, 'Join all Product names into one text separated by ", " (in table order).', 'Combine the Product column into a single comma-and-space separated list.')
    return t, {}, q, t.free_cell(), f'=TEXTJOIN(", ",TRUE,{t.rng("Product")})', ", ".join(r[1] for r in t.rows)


TRAIN_FAMILIES = {f.__name__[2:]: f for f in [
    f_sumif, f_sumifs2, f_countifs, f_countif_text, f_averageifs, f_maxifs, f_minifs, f_index_match, f_vlookup,
    f_iferror, f_approx_lookup, f_wavg, f_sumproduct_multi, f_pct_change, f_if_tier, f_ifs, f_and_or, f_round_avg,
    f_roundup, f_median, f_stdev, f_large_k, f_rank, f_pmt, f_fv, f_pv, f_npv, f_irr, f_nper, f_month_sum,
    f_sumifs_dates, f_eomonth, f_datedif_days, f_year_count, f_first_name, f_last_name, f_upper_concat, f_substitute,
    f_len_trim, f_choose, f_xlookup, f_countblank]}
HELDOUT_FAMILIES = {f.__name__[2:]: f for f in [f_xnpv, f_networkdays, f_two_way, f_textjoin]}


def formula_task(rng, family, fn):
    t, extra, question, target, formula, value = fn(rng)
    sheet = rng.choice(SHEETS)
    lead = pick(rng, f"Write the formula for cell {target} on sheet '{sheet}'.", f"What formula goes in {target}?", f"Give the Excel formula for {target}.")
    prompt = (f"{render(sheet, t, extra)}\n\nTask: {question}\n{lead} Answer as `{target}: =FORMULA`, then one short line of explanation.")
    fn_name = formula[1:].split("(")[0] or "a formula"
    answer = f"{target}: {formula}\nUses {fn_name} so the result recalculates when the data changes."
    return {"kind": "formula", "family": family, "prompt": prompt, "answer": answer, "target": target, "sheet": sheet,
            "origin": [t.r0, t.c0], "gold_formula": formula, "gold_value": value, "header": t.header, "rows": t.rows,
            "extra": {k: v[1] for k, v in extra.items()}}


# ---- openpyxl code families: return (prompt, gold_code, checks) ----

def _sales_rows(rng, n):
    return [[rng.choice(REGIONS), rng.choice(PRODUCTS), rng.randint(1, 60), round(rng.uniform(2, 90), 2)] for _ in range(n)]

def c_total_row(rng):
    h = ["Region", "Product", "Units", "Price"]; rows = _sales_rows(rng, rng.randint(5, 9)); n = len(rows) + 1
    prompt = (f"Write a Python openpyxl script that creates a workbook with a sheet named 'Sales', writes the header {h} in row 1 "
              f"and these rows starting at row 2: {rows}. In row {n + 1}, put 'Total' in A{n + 1} and a SUM formula for Units in C{n + 1}. "
              f"Save to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\n\nwb = Workbook()\nws = wb.active\nws.title = 'Sales'\nws.append({h})\n"
            f"for row in {rows}:\n    ws.append(row)\nws['A{n + 1}'] = 'Total'\nws['C{n + 1}'] = '=SUM(C2:C{n})'\nwb.save('{OUTPUT_PATH}')\n")
    return prompt, code, {"sheet": "Sales", "formula_cells": [f"C{n + 1}"], "values": {f"C{n + 1}": sum(r[2] for r in rows)}}

def c_revenue_col(rng):
    h = ["Region", "Product", "Units", "Price"]; rows = _sales_rows(rng, rng.randint(5, 8)); n = len(rows) + 1
    prompt = (f"Write a Python openpyxl script that creates a workbook (sheet 'Data') with header {h} and rows {rows} starting at row 2. "
              f"Add a column E titled 'Revenue' with a formula Units*Price in every data row, and a grand total of Revenue in E{n + 1} using SUM. "
              f"Save to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\n\nwb = Workbook()\nws = wb.active\nws.title = 'Data'\nws.append({h + ['Revenue']})\n"
            f"for i, row in enumerate({rows}, start=2):\n    ws.append(row + [f'=C{{i}}*D{{i}}'])\n"
            f"ws['E{n + 1}'] = '=SUM(E2:E{n})'\nwb.save('{OUTPUT_PATH}')\n")
    vals = {f"E{i}": r[2] * r[3] for i, r in enumerate(rows, start=2)}
    vals[f"E{n + 1}"] = sum(vals.values())
    return prompt, code, {"sheet": "Data", "formula_cells": list(vals), "values": vals}

def c_formatting(rng):
    h = ["Region", "Product", "Units", "Price"]; rows = _sales_rows(rng, rng.randint(4, 7)); n = len(rows) + 1
    prompt = (f"Write a Python openpyxl script that writes header {h} and rows {rows} to sheet 'Report', makes the header row bold, "
              f"formats D2:D{n} as currency '$#,##0.00', freezes panes below the header, and saves to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\nfrom openpyxl.styles import Font\n\nwb = Workbook()\nws = wb.active\nws.title = 'Report'\n"
            f"ws.append({h})\nfor row in {rows}:\n    ws.append(row)\nfor cell in ws[1]:\n    cell.font = Font(bold=True)\n"
            f"for r in range(2, {n + 1}):\n    ws[f'D{{r}}'].number_format = '$#,##0.00'\nws.freeze_panes = 'A2'\nwb.save('{OUTPUT_PATH}')\n")
    return prompt, code, {"sheet": "Report", "bold": "A1", "freeze": "A2", "numfmt": {"D2": "$"}}

def c_bar_chart(rng):
    rows = [[m, rng.randint(1000, 9000)] for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]]
    prompt = (f"Write a Python openpyxl script that writes header ['Month', 'Revenue'] and rows {rows} to sheet 'Chart', adds a bar chart "
              f"of Revenue by Month anchored at D2, and saves to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\nfrom openpyxl.chart import BarChart, Reference\n\nwb = Workbook()\nws = wb.active\nws.title = 'Chart'\n"
            f"ws.append(['Month', 'Revenue'])\nfor row in {rows}:\n    ws.append(row)\nchart = BarChart()\nchart.title = 'Revenue by Month'\n"
            f"data = Reference(ws, min_col=2, min_row=1, max_row={len(rows) + 1})\ncats = Reference(ws, min_col=1, min_row=2, max_row={len(rows) + 1})\n"
            f"chart.add_data(data, titles_from_data=True)\nchart.set_categories(cats)\nws.add_chart(chart, 'D2')\nwb.save('{OUTPUT_PATH}')\n")
    return prompt, code, {"sheet": "Chart", "chart": True}

def c_validation(rng):
    opts = rng.sample(REGIONS, 4)
    prompt = (f"Write a Python openpyxl script that creates sheet 'Form' with header 'Region' in A1 and adds a dropdown data validation "
              f"list allowing only {', '.join(opts)} for A2:A50. Save to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\nfrom openpyxl.worksheet.datavalidation import DataValidation\n\nwb = Workbook()\nws = wb.active\nws.title = 'Form'\n"
            f"ws['A1'] = 'Region'\ndv = DataValidation(type='list', formula1='\"{','.join(opts)}\"', allow_blank=True)\nws.add_data_validation(dv)\n"
            f"dv.add('A2:A50')\nwb.save('{OUTPUT_PATH}')\n")
    return prompt, code, {"sheet": "Form", "validation": "A2"}

def c_conditional_format(rng):
    rows = _sales_rows(rng, rng.randint(5, 8)); n = len(rows) + 1; th = rng.choice([20, 30, 40])
    prompt = (f"Write a Python openpyxl script that writes header ['Region', 'Product', 'Units', 'Price'] and rows {rows} to sheet 'Data', "
              f"adds a total of Units in C{n + 1} with a SUM formula, and saves to '{OUTPUT_PATH}'. Output only the code.")
    code = (f"from openpyxl import Workbook\n\nwb = Workbook()\nws = wb.active\nws.title = 'Data'\nws.append(['Region', 'Product', 'Units', 'Price'])\n"
            f"for row in {rows}:\n    ws.append(row)\nws['C{n + 1}'] = '=SUM(C2:C{n})'\nwb.save('{OUTPUT_PATH}')\n")
    return prompt, code, {"sheet": "Data", "formula_cells": [f"C{n + 1}"], "values": {f"C{n + 1}": sum(r[2] for r in rows)}}


TRAIN_CODE = {f.__name__[2:]: f for f in [c_total_row, c_revenue_col, c_formatting, c_bar_chart, c_conditional_format]}
HELDOUT_CODE = {f.__name__[2:]: f for f in [c_validation]}


def code_task(rng, family, fn):
    prompt, code, checks = fn(rng)
    return {"kind": "code", "family": family, "prompt": prompt, "answer": f"```python\n{code}```", "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "bench"], required=True)
    ap.add_argument("--n-formula", type=int, default=1400)
    ap.add_argument("--n-code", type=int, default=300)
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--seed", type=int, default=987654, help="bench seed (dev sets use a different one)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "train":
        rng = random.Random(1234)
        fams = list(TRAIN_FAMILIES.items())
        rows = [formula_task(rng, *fams[k % len(fams)]) for k in range(a.n_formula)]  # balanced across families
        cfams = list(TRAIN_CODE.items())
        rows += [code_task(rng, *cfams[k % len(cfams)]) for k in range(a.n_code)]
        rng.shuffle(rows)
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": r["prompt"]},
                                                 {"role": "assistant", "content": r["answer"]}],
                                    "source": f"excel_synth/{r['family']}"}, default=str) + "\n")
    else:
        rng = random.Random(a.seed)  # disjoint from the train seed
        rows = []
        for split, fams in (("in_dist", TRAIN_FAMILIES), ("held_out", HELDOUT_FAMILIES)):
            for fam, fn in fams.items():
                per = a.per_family * (2 if split == "held_out" else 1)
                rows += [dict(formula_task(rng, fam, fn), split=split) for _ in range(per)]
        for split, fams in (("in_dist", TRAIN_CODE), ("held_out", HELDOUT_CODE)):
            for fam, fn in fams.items():
                rows += [dict(code_task(rng, fam, fn), split=split) for _ in range(6)]
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
    print(f"Wrote {len(rows)} {a.split} rows to {a.out}")


if __name__ == "__main__":
    main()
