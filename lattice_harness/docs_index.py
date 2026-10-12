"""
Docs index behind the assistant-only `lattice_docs` tool: Lattice's markdown docs split at headings, ranked with BM25.

The Rust side builds the same index from the docs embedded in the app at build time, so a new Lattice release updates
how-to answers without retraining. Chunking rule: a chunk is a `##`/`###` section (heading path + body), long sections are
cut at paragraph breaks into pieces of at most MAX_CHARS. Tokens: lowercase runs of [a-z0-9._-] (keeps `home.bold`,
`lattice-cli`, `--connect`).
"""
import math, os, re
from collections import Counter

DOC_FILES = ["README.md", "docs/cli.md", "docs/mcp.md", "docs/control-protocol.md", "docs/formula-input.md",
             "docs/cell-pictures.md", "docs/xlsb-import.md", "docs/ods-import.md", "docs/architecture.md"]
MAX_CHARS, TOP_K = 1400, 3
TOKEN = re.compile(r"[a-z0-9][a-z0-9._-]*")


def tokens(text):
    return [t.strip(".-_") for t in TOKEN.findall(text.lower()) if len(t.strip(".-_")) > 1]


def chunk_markdown(name, text):
    chunks, path, body = [], [], []

    def flush():
        b = "\n".join(body).strip()
        if not b:
            return
        title = " › ".join([name] + path)
        paras, cur = b.split("\n\n"), ""
        for p in paras:
            if cur and len(cur) + len(p) + 2 > MAX_CHARS:
                chunks.append((title, cur))
                cur = ""
            cur = f"{cur}\n\n{p}" if cur else p
        if cur:
            chunks.append((title, cur[: MAX_CHARS * 2]))

    for line in text.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            path = path[: max(0, level - 2)] + [m.group(2).strip()] if level > 1 else []
        else:
            body.append(line)
    flush()
    return chunks


class DocsIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.toks = [tokens(t + " " + b) for t, b in chunks]
        self.df = Counter(w for ts in self.toks for w in set(ts))
        self.avg = sum(len(t) for t in self.toks) / max(1, len(self.toks))

    @classmethod
    def from_repo(cls, root):
        chunks = []
        for rel in DOC_FILES:
            p = os.path.join(root, rel)
            if os.path.exists(p):
                chunks += chunk_markdown(os.path.basename(rel), open(p, encoding="utf-8").read())
        return cls(chunks)

    def search(self, query, k=TOP_K, k1=1.2, b=0.75):
        q = tokens(query)
        n = len(self.chunks)
        scored = []
        for i, ts in enumerate(self.toks):
            tf = Counter(ts)
            s = 0.0
            for w in q:
                if w in tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(ts) / self.avg))
            if s > 0:
                scored.append((s, i))
        return [self.chunks[i] for _, i in sorted(scored, key=lambda x: (-x[0], x[1]))[:k]]

    def render(self, query):
        hits = self.search(query)
        if not hits:
            return "No documentation matches; try other words."
        return "\n\n".join(f"## {t}\n{b}" for t, b in hits)
