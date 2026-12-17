"""Core (no extras): streamed OpenAI-compatible responses and async tools."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import merkletape as mt
from merkletape.core.events import Effect
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import load_events, verify_run
from merkletape.testing import ScriptedChatClient


def _policy(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"content": "The answer is forty-two, as recorded."}


def _agent(chunk: int, calls: list[int]) -> Any:
    def agent(rt: mt.Session, task: Any) -> str:
        chat = ScriptedChatClient(_policy, chunk_size=chunk)
        llm = rt.wrap_llm(chat)
        parts = []
        for chunk_obj in llm.chat.completions.create(model="m", messages=[], stream=True):
            for choice in chunk_obj["choices"]:
                parts.append(choice["delta"].get("content") or "")
        calls.append(chat.calls)
        return "".join(parts)

    return agent


def test_stream_is_assembled_hashed_once_and_digested(tmp_path: Path) -> None:
    calls: list[int] = []
    path = tmp_path / "s.mtape"
    res = mt.run(path, _agent(4, calls), None)
    assert res.output == "The answer is forty-two, as recorded."
    events = load_events(open_bundle(path), res.run_id)
    (resp,) = [e for e in events if e["event_type"] == "LLM_RESPONSE"]
    stream = resp["obs"]["info"]["stream"]
    assert stream["chunks"] > 1 and stream["chunk_digest"].startswith("sha256:")
    assert verify_run(open_bundle(path), res.run_id).ok
    calls.clear()
    rep = mt.replay(path, _agent(7, calls), store=False)
    assert rep.matched and rep.output == res.output and calls == [0]


def test_async_tools_complete_in_recorded_order(tmp_path: Path) -> None:
    def agent(rt: mt.Session, task: Any) -> list[int]:
        @rt.tool(effect=Effect.READ_ONLY)
        async def slow(n: int) -> int:
            if rt.live_capable:
                await asyncio.sleep(0.001 * (5 - n))
            return n * n

        async def main() -> list[int]:
            order: list[int] = []

            async def one(n: int) -> None:
                await slow(n=n)
                order.append(n)

            await asyncio.gather(*(one(n) for n in range(5)))
            return order

        return asyncio.run(main())

    path = tmp_path / "a.mtape"
    res = mt.run(path, agent, None)
    assert res.output == [4, 3, 2, 1, 0]
    rep = mt.replay(path, agent, store=False)
    assert rep.matched and rep.output == res.output
    loose = mt.replay(path, agent, store=False, reimpose_order=False)
    assert loose.certificate.divergence["divergence_reason"] == "ORDERING_DIVERGENCE"


def _fanout_agent(rt: mt.Session, task: Any) -> dict[str, int]:
    @rt.tool(effect=Effect.READ_ONLY)
    async def square(n: int) -> int:
        if rt.live_capable:
            await asyncio.sleep(0.001 * (5 - n))
        return n * n

    async def main() -> dict[str, int]:
        values = await asyncio.gather(*(square(n=n) for n in range(5)))
        return {str(n): v for n, v in zip(range(5), values, strict=True)}

    return asyncio.run(main())


def test_fork_inside_a_concurrent_fanout(tmp_path: Path) -> None:
    from merkletape.core.store.bundle import open_bundle
    from merkletape.core.verify import load_events
    from merkletape.runtime.guarded import Intervention

    path = tmp_path / "f.mtape"
    res = mt.run(path, _fanout_agent, None)
    events = load_events(open_bundle(path), res.run_id)
    results = [e for e in events if e["event_type"] == "TOOL_RESULT"]
    mid = results[2]
    # identity fork at a result while other calls are still in flight: same outcome, and every
    # in-flight call gets its own recorded result
    fk = mt.fork(path, _fanout_agent, at=mid["seq"])
    assert fk.output == res.output == {str(n): n * n for n in range(5)}
    # the intervention lands on the call recorded at the fork point, not on whichever finishes
    target = mid["payload"]["result"]
    fk2 = mt.fork(path, _fanout_agent, at=mid["seq"], run_id=res.run_id, intervention=Intervention(
        "tool_result", (("/payload/result", -1),)))
    changed = {k: v for k, v in fk2.output.items() if v != res.output[k]}
    assert changed == {k: -1 for k, v in res.output.items() if v == target}
