"""Tiny MCP server run over stdio by tests/adapters/test_mcp_stdio.py.

Every real execution of the charge tool appends a line to the file named by MT_CHARGE_LOG, so
the test can count real side effects independently of the trace.
"""

import os
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("merkletape-test")


@server.tool(name="add", description="Add two integers.",
             annotations=ToolAnnotations.model_validate({"read_only_hint": True}),
             structured_output=True)
def add(a: int, b: int) -> dict[str, int]:
    return {"sum": a + b}


@server.tool(name="charge", description="Charge an amount (irreversible).",
             structured_output=True)
def charge(amount: int) -> dict[str, int | str]:
    with open(os.environ["MT_CHARGE_LOG"], "a") as fh:
        fh.write(f"{amount}\n")
    return {"charged": amount, "status": "ok"}


if __name__ == "__main__":
    sys.exit(server.run("stdio"))
