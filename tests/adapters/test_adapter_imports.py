"""Optional-dependency behavior: the core never imports a framework; a missing extra raises an
ImportError naming the pip extra."""

from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from merkletape.adapters.base import require

ADAPTERS = {
    "merkletape.adapters.langgraph": ("langchain_core", "langgraph"),
    "merkletape.adapters.openai_agents": ("agents", "openai-agents"),
}


def _hide(monkeypatch: pytest.MonkeyPatch, dep: str) -> None:
    for name in list(sys.modules):
        if name == dep or name.startswith(dep + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, dep, None)  # makes "import dep" raise ImportError


def test_require_names_the_extra() -> None:
    with pytest.raises(ImportError, match=r"pip install 'merkletape\[langgraph\]'"):
        require("merkletape_no_such_module", "langgraph")
    with pytest.raises(ImportError, match=r"pip install 'merkletape\[openai-agents\]'"):
        require("merkletape_no_such_module", "openai_agents")


def test_core_import_pulls_in_no_framework() -> None:
    code = (
        "import sys, merkletape, merkletape.cli.main, merkletape.adapters.openai_compat;"
        "bad = [m for m in ('mcp', 'langgraph', 'langchain_core', 'agents', 'openai', "
        "'pydantic') if m in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == ""


@pytest.mark.parametrize("module", sorted(ADAPTERS))
def test_missing_extra_message(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dep, extra = ADAPTERS[module]
    _hide(monkeypatch, dep)
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(ImportError, match=rf"merkletape\[{extra}\]"):
        importlib.import_module(module)


def test_mcp_adapter_works_without_the_mcp_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The raw MCP adapter only needs a client object or a send() callable; without the mcp
    package it returns plain dicts instead of mcp.types models."""
    _hide(monkeypatch, "mcp")
    monkeypatch.delitem(sys.modules, "merkletape.adapters.mcp", raising=False)
    from merkletape.adapters.mcp import MCPJsonRpcProxy

    async def send(msg: dict[str, Any]) -> dict[str, Any]:
        if msg["method"] == "tools/list":
            result: dict[str, Any] = {"tools": [{"name": "echo",
                                                 "inputSchema": {"type": "object"},
                                                 "annotations": {"readOnlyHint": True}}]}
        else:
            result = {"content": [{"type": "text", "text": "hi"}], "isError": False}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result}

    def agent(rt: mt.Session, task: Any) -> Any:
        async def body() -> Any:
            proxy = MCPJsonRpcProxy(rt, send)
            await proxy.request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            r = await proxy.request({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                     "params": {"name": "echo", "arguments": {}}})
            return r["result"]["content"][0]["text"]

        return asyncio.run(body())

    res = mt.run(tmp_path / "rpc.mtape", agent, None)
    assert res.output == "hi"
    assert mt.replay(tmp_path / "rpc.mtape", agent, store=False).matched
