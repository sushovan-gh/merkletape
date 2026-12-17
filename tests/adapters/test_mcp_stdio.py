"""Raw MCP adapter against a real MCP server subprocess over stdio."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

import merkletape as mt  # noqa: E402
from merkletape.adapters.mcp import LIST_TOOLS, MCPClientProxy  # noqa: E402
from merkletape.core.store.bundle import open_bundle  # noqa: E402
from merkletape.core.verify import load_events  # noqa: E402
from merkletape.runtime.guarded import Intervention  # noqa: E402

SERVER = Path(__file__).with_name("stdio_server.py")


def _agent(log: Path, connects: list[int]) -> Any:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)],
                                   env={**os.environ, "MT_CHARGE_LOG": str(log)})

    def connect() -> Any:
        connects.append(1)
        return Client(params)

    async def body(rt: mt.Session) -> dict[str, Any]:
        async with MCPClientProxy.open(rt, connect) as client:
            listed = await client.list_tools()
            names = sorted(t.name for t in listed.tools)
            added = await client.call_tool("add", {"a": 2, "b": 3})
            charged = await client.call_tool("charge", {"amount": added.structured_content["sum"]})
            return {"tools": names, "charged": charged.structured_content}

    def agent(rt: mt.Session, task: Any) -> Any:
        return asyncio.run(body(rt))

    return agent


def test_stdio_record_replay_fork(tmp_path: Path) -> None:
    log = tmp_path / "charges.log"
    connects: list[int] = []
    agent = _agent(log, connects)
    path = tmp_path / "stdio.mtape"
    res = mt.run(path, agent, None)
    assert res.output == {"tools": ["add", "charge"], "charged": {"charged": 5, "status": "ok"}}
    assert log.read_text() == "5\n"
    events = load_events(open_bundle(path), res.run_id)
    calls = {e["actor"]["name"]: e for e in events if e["event_type"] == "TOOL_CALL"}
    assert set(calls) == {LIST_TOOLS, "add", "charge"}
    assert all(c["payload"]["tool_schema_digest"].startswith("sha256:") for c in calls.values())

    # offline replay: no connection, no server process, no new charge
    connects.clear()
    rep = mt.replay(path, agent, store=False)
    assert rep.matched and rep.output == res.output
    assert connects == [] and log.read_text() == "5\n"

    # fork with a fault on add: the agent continues live, but charge (no annotations, so
    # IRREVERSIBLE) is never executed against the real server outside RECORD
    at = next(e["seq"] for e in events
              if e["event_type"] == "TOOL_RESULT" and e["actor"]["name"] == "add")
    fk = mt.fork(path, agent, at=at,
                 intervention=Intervention.fault("MALFORMED_PAYLOAD", {}, k=1, seed=3))
    assert connects  # the fork reconnects for live reads
    assert log.read_text() == "5\n"
    child = load_events(open_bundle(path), fk.run_id)
    charge_results = [e for e in child if e["event_type"] == "TOOL_RESULT"
                      and e["actor"]["name"] == "charge" and e["seq"] > at]
    for e in charge_results:
        assert not e["payload"].get("guard", {}).get("action", "").startswith("LIVE")
