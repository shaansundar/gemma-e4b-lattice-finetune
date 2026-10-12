"""
LatticeMCP — drive a headless Lattice engine through `lattice-cli mcp` (newline-delimited JSON-RPC 2.0 on stdio).

The in-app assistant calls the same 21 MCP tools in-process (lattice_mcp::Backend over the live session); training data
and evals use this client so tool semantics are identical. Each instance owns one engine session.

Usage:
    with LatticeMCP(sample="sales") as lx:
        ok, res = lx.call("read_range", {"range": "B4:I6"})
"""
import json, os, select, subprocess, time

DEFAULT_CLI = os.environ.get("LATTICE_CLI", os.path.expanduser("~/code/Lattice/lattice/target/release/lattice-cli"))
if not os.path.exists(DEFAULT_CLI):
    DEFAULT_CLI = os.path.expanduser("~/code/Lattice/lattice/target/debug/lattice-cli")


class LatticeError(RuntimeError):
    pass


class LatticeMCP:
    def __init__(self, sample=None, path=None, cli=None, timeout=30.0):
        args = [cli or DEFAULT_CLI, "mcp"]
        if path:
            args += ["--in", path]
        elif sample:
            args += ["--sample", sample]
        self.timeout = timeout
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self._id = 0
        self._rpc("initialize", {"protocolVersion": "2025-06-18"})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg):
        if self.p.poll() is not None:
            raise LatticeError(f"lattice-cli exited with {self.p.returncode}")
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def _rpc(self, method, params):
        self._id += 1
        rid = self._id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.time() + self.timeout
        while True:
            left = deadline - time.time()
            if left <= 0 or not select.select([self.p.stdout], [], [], left)[0]:
                self.close()
                raise LatticeError(f"{method}: no reply within {self.timeout:.0f}s")
            line = self.p.stdout.readline()
            if not line:
                raise LatticeError(f"{method}: lattice-cli closed stdout")
            msg = json.loads(line)
            if msg.get("id") == rid:
                if "error" in msg:
                    raise LatticeError(f"{method}: {msg['error'].get('message', msg['error'])}")
                return msg["result"]

    def tools(self):
        return self._rpc("tools/list", {})["tools"]

    def call(self, name, args=None):
        """-> (ok, payload): payload is the parsed JSON result, or the error text when ok is False.
        Protocol-level problems (unknown tool, bad argument types) also come back as ok=False, never raised."""
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": args or {}})
        except LatticeError as e:
            if self.p.poll() is not None:
                raise
            return False, str(e)
        text = "".join(c.get("text", "") for c in res.get("content", []))
        if res.get("isError"):
            return False, text
        try:
            return True, json.loads(text)
        except json.JSONDecodeError:
            return True, text

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=5)
            except Exception:
                self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
