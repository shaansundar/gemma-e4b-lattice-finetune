"""
Trajectory — build one training row by running scripted tool calls through the real harness.

    t = Trajectory(mcp, docs, request="Sort by revenue, highest first")
    t.call("sort_range", keys=["H desc"], range="A1:H40", header=True)
    t.answer("Sorted A2:H40 by Revenue, highest first.")
    row = t.row(source="cmd.sort")      # None if any call failed (the row would teach a broken step)

Observations come from HarnessBackend, so they are exactly what the in-app model will see. `turn([...])` puts several
independent calls in one assistant turn (fewer round trips: cheaper on CPU).
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit.chat import assistant_tool_message, tool_message
from lattice_harness.backend import HarnessBackend
from lattice_harness.prompt import TOOLS, snapshot, system_message, user_message


class Trajectory:
    def __init__(self, mcp, docs=None, request="", confirm=None, context=None):
        self.mcp = mcp
        self.backend = HarnessBackend(mcp, docs=docs, confirm=confirm)
        self.msgs = [system_message(), user_message(context if context is not None else snapshot(mcp), request)]
        self.k = 0
        self.failed = []

    def turn(self, calls):
        """calls: [(name, args)] issued together; returns their observations."""
        calls = [{"name": n, "arguments": a} for n, a in calls]
        self.msgs.append(assistant_tool_message(calls, self.k))
        obs = []
        for c in calls:
            o = self.backend.run(c["name"], c["arguments"])
            if o.startswith("ERROR:"):
                self.failed.append((c, o))
            self.msgs.append(tool_message(f"call_{self.k}", c["name"], o))
            self.k += 1
            obs.append(o)
        return obs

    def call(self, name, **args):
        return self.turn([(name, args)])[0]

    def answer(self, text):
        self.msgs.append({"role": "assistant", "content": text})

    def row(self, source, allow_errors=False, **extra):
        if self.failed and not allow_errors:
            return None
        return {"messages": self.msgs, "enable_thinking": False, "source": source, **extra}  # tools: listed in the system prompt
