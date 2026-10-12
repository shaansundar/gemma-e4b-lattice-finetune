"""
Synthetic workbooks for Lattice training tasks: realistic small business tables written into a headless Lattice session.

make_table(rng) -> Table with the layout the task templates need (header row, data rows, column letters by role).
All values are generated here (no third-party data); names come from short hand-written lists.
"""
import datetime as dt
from dataclasses import dataclass, field

FIRST = ["Ava", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hiro", "Isla", "Jonas", "Kira", "Liam", "Maya", "Nikhil",
         "Olga", "Pablo", "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wen", "Yusuf", "Zara"]
LAST = ["Adams", "Bose", "Chen", "Diaz", "Evans", "Fischer", "Gupta", "Haddad", "Ito", "Jensen", "Kim", "Lopez", "Moreau",
        "Novak", "Okafor", "Patel", "Quinn", "Rossi", "Silva", "Tanaka", "Ueda", "Varga", "Weber", "Young", "Zhou"]
REGIONS = ["North", "South", "East", "West", "Central"]
PRODUCTS = ["Laptop", "Monitor", "Keyboard", "Mouse", "Headset", "Webcam", "Dock", "Tablet"]
DEPTS = ["Sales", "Engineering", "Finance", "Marketing", "Support", "Operations"]
TITLES = ["Analyst", "Manager", "Engineer", "Specialist", "Coordinator", "Director"]
CATS = ["Office", "Travel", "Software", "Meals", "Hardware", "Training"]
VENDORS = ["Acme Supply", "Brightline", "Cobalt IT", "Delta Air", "Evergreen Cafe", "Fable Books", "Granite Labs"]
ITEMS = [("Notebook A5", "Stationery"), ("Gel Pen", "Stationery"), ("Desk Lamp", "Furniture"), ("Office Chair", "Furniture"),
         ("USB-C Cable", "Electronics"), ("Power Bank", "Electronics"), ("Water Bottle", "Kitchen"), ("Coffee Beans", "Kitchen"),
         ("Stapler", "Stationery"), ("Monitor Arm", "Furniture"), ("HDMI Adapter", "Electronics"), ("Tea Box", "Kitchen")]
STATUS = ["Open", "In Progress", "Done", "Blocked"]
SUBJECTS = ["Math", "Science", "English", "History"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def col_letter(n):
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


@dataclass
class Table:
    kind: str
    header: list
    rows: list
    c0: int = 1                     # first column index (1 = A)
    r0: int = 1                     # header row
    title: str = ""                 # optional title placed two rows above the header
    roles: dict = field(default_factory=dict)   # role -> column name: num, money, cat, date, text, pct, id, bool
    sheet: str = "Sheet1"

    def letter(self, name):
        return col_letter(self.c0 + self.header.index(name))

    @property
    def last_row(self):
        return self.r0 + len(self.rows)

    @property
    def last_col(self):
        return col_letter(self.c0 + len(self.header) - 1)

    @property
    def first_col(self):
        return col_letter(self.c0)

    def rng(self, header=True):
        return f"{self.first_col}{self.r0 if header else self.r0 + 1}:{self.last_col}{self.last_row}"

    def col_rng(self, name, header=False):
        L = self.letter(name)
        return f"{L}{self.r0 if header else self.r0 + 1}:{L}{self.last_row}"

    def header_rng(self):
        return f"{self.first_col}{self.r0}:{self.last_col}{self.r0}"

    def values(self, name):
        i = self.header.index(name)
        return [r[i] for r in self.rows]

    def write(self, mcp):
        cells = [self.header] + self.rows
        ok, res = mcp.call("write_range", {"range": f"{self.first_col}{self.r0}", "values": cells})
        if not ok:
            raise RuntimeError(f"write failed: {res}")
        if self.title:
            mcp.call("set_cell", {"cell": f"{self.first_col}{self.r0 - 2}", "input": self.title})
        if self.sheet != "Sheet1":
            mcp.call("execute_command", {"command": "sheet.rename", "params": {"name": self.sheet}})


def _date(rng, start=dt.date(2026, 1, 5), span=300):
    return (start + dt.timedelta(days=rng.randrange(span))).isoformat()


def _person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def make_table(rng, kind=None, n=None):
    kind = kind or rng.choice(["orders", "employees", "inventory", "expenses", "grades", "projects", "monthly", "web"])
    n = n or rng.choice([8, 10, 12, 15, 18, 24, 30, 40])
    if kind == "orders":
        header = ["Order ID", "Date", "Region", "Rep", "Product", "Units", "Unit Price"]
        rows = []
        for i in range(n):
            p = rng.choice(PRODUCTS)
            rows.append([f"SO-{1040 + i}", _date(rng), rng.choice(REGIONS), _person(rng), p, rng.randint(1, 40),
                         {"Laptop": 1199, "Monitor": 289, "Keyboard": 79, "Mouse": 39, "Headset": 129, "Webcam": 99,
                          "Dock": 219, "Tablet": 649}[p]])
        roles = {"id": "Order ID", "date": "Date", "cat": "Region", "text": "Rep", "cat2": "Product", "num": "Units", "money": "Unit Price"}
        title = "Order Log 2026"
    elif kind == "employees":
        header = ["Employee", "Department", "Title", "Hire Date", "Salary", "Rating"]
        rows = [[_person(rng), rng.choice(DEPTS), rng.choice(TITLES), _date(rng, dt.date(2015, 1, 1), 3800),
                 rng.randrange(52000, 168000, 500), rng.choice([1, 2, 3, 3, 4, 4, 5])] for _ in range(n)]
        roles = {"text": "Employee", "cat": "Department", "cat2": "Title", "date": "Hire Date", "money": "Salary", "num": "Rating"}
        title = "Staff Directory"
    elif kind == "inventory":
        header = ["SKU", "Item", "Category", "In Stock", "Reorder Level", "Unit Cost"]
        picks = [ITEMS[i % len(ITEMS)] for i in rng.sample(range(len(ITEMS)), min(n, len(ITEMS)))] + \
                [rng.choice(ITEMS) for _ in range(max(0, n - len(ITEMS)))]
        rows = [[f"SKU-{3100 + i}", it, cat, rng.randint(0, 250), rng.choice([10, 20, 25, 50]), round(rng.uniform(1.5, 180), 2)]
                for i, (it, cat) in enumerate(picks)]
        roles = {"id": "SKU", "text": "Item", "cat": "Category", "num": "In Stock", "num2": "Reorder Level", "money": "Unit Cost"}
        title = "Inventory"
    elif kind == "expenses":
        header = ["Date", "Category", "Vendor", "Amount", "Reimbursed"]
        rows = [[_date(rng), rng.choice(CATS), rng.choice(VENDORS), round(rng.uniform(8, 1400), 2), rng.choice([True, False])] for _ in range(n)]
        roles = {"date": "Date", "cat": "Category", "text": "Vendor", "money": "Amount", "bool": "Reimbursed"}
        title = "Expense Report"
    elif kind == "grades":
        header = ["Student"] + SUBJECTS
        rows = [[_person(rng)] + [rng.randint(48, 100) for _ in SUBJECTS] for _ in range(n)]
        roles = {"text": "Student", "num": "Math", "num2": "Science", "num3": "English", "num4": "History"}
        title = "Term Grades"
    elif kind == "projects":
        header = ["Task", "Owner", "Status", "Start", "Due", "Hours"]
        verbs = ["Draft", "Review", "Test", "Design", "Ship", "Plan", "Audit", "Migrate"]
        nouns = ["pricing page", "Q3 report", "login flow", "data import", "invoice template", "onboarding", "API docs", "backup job"]
        rows = []
        for _ in range(n):
            s = dt.date(2026, 2, 1) + dt.timedelta(days=rng.randrange(120))
            rows.append([f"{rng.choice(verbs)} {rng.choice(nouns)}", rng.choice(FIRST), rng.choice(STATUS), s.isoformat(),
                         (s + dt.timedelta(days=rng.randint(3, 40))).isoformat(), rng.randint(2, 60)])
        roles = {"text": "Task", "cat2": "Owner", "cat": "Status", "date": "Start", "date2": "Due", "num": "Hours"}
        title = "Project Tracker"
    elif kind == "monthly":
        k = min(n, 12)
        header = ["Month", "Revenue", "Costs"]
        rev = rng.randint(40000, 90000)
        rows = []
        for m in MONTHS[:k]:
            rev = int(rev * rng.uniform(0.9, 1.15))
            rows.append([m, rev, int(rev * rng.uniform(0.55, 0.85))])
        roles = {"cat": "Month", "money": "Revenue", "money2": "Costs"}
        title = "Monthly P&L"
        n = k
    else:  # web
        pages = ["/home", "/pricing", "/blog", "/docs", "/signup", "/login", "/about", "/careers", "/contact", "/features",
                 "/changelog", "/status", "/support", "/partners", "/security"]
        k = min(n, len(pages))
        header = ["Page", "Visits", "Bounce Rate", "Avg Seconds"]
        rows = [[pg, rng.randint(300, 48000), f"{rng.randint(18, 78)}%", rng.randint(12, 240)] for pg in rng.sample(pages, k)]
        roles = {"text": "Page", "num": "Visits", "pct": "Bounce Rate", "num2": "Avg Seconds"}
        title = "Web Traffic — Last 30 Days"
        n = k
    placed_title = rng.random() < 0.35
    c0 = 1 if rng.random() < 0.75 else rng.choice([2, 3])
    r0 = 3 if placed_title else (1 if rng.random() < 0.8 else rng.choice([2, 4]))
    return Table(kind, header, rows, c0=c0, r0=r0, title=title if placed_title else "", roles=roles)
