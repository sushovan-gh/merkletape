"""Framework-independent definitions of the three benchmark workloads (section 5.1).

Each workload has an external world (with counters for every real executor call), typed async
tool implementations, a deterministic scripted policy that plays the model, and an oracle.
The policies read a framework-neutral history, so the LangGraph, OpenAI Agents SDK and raw MCP
implementations make exactly the same decisions.

W1 retrieval QA: read-only search/fetch, two hops, then an answer.
W2 refund: READ_ONLY lookup with a state probe, IRREVERSIBLE issue_refund with a state probe,
REVERSIBLE notify_customer with a compensator; retries tool errors, stops on guard blocks.
W3 parallel lookup: fan-out of four concurrent price lookups, then aggregation.
"""

from __future__ import annotations

import ast
import asyncio
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from merkletape.core.events import Effect
from merkletape.runtime.state import StateObservation

History = list[dict[str, Any]]
Decision = dict[str, Any]

WORKLOADS = ("w1_retrieval", "w2_refund", "w3_parallel")


def parse_tool_output(text: Any) -> Any:
    """Tool output as data, whatever the framework turned it into (JSON or a Python repr)."""
    if not isinstance(text, str):
        return text
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except (ValueError, SyntaxError, TypeError):
            continue
    return text


def is_error(content: Any) -> bool:
    if isinstance(content, str):
        head = content.strip().lower()
        return head.startswith("error") or "guardviolation" in head
    if isinstance(content, Mapping):
        return bool(content.get("isError"))
    return False


def tool_messages(history: History) -> list[dict[str, Any]]:
    return [m for m in history if m.get("role") == "tool"]


def last_call_args(history: History, name: str) -> dict[str, Any]:
    for m in reversed(history):
        for tc in m.get("tool_calls") or []:
            if tc["name"] == name:
                return dict(tc["args"])
    return {}


def _retry_or_fail(history: History, name: str, limit: int, failure: str) -> Decision:
    """Retry the failed call (same arguments) until limit consecutive failures."""
    fails = 0
    for m in reversed(tool_messages(history)):
        if m.get("name") == name and is_error(m.get("content")):
            fails += 1
        else:
            break
    if fails >= limit:
        return {"content": failure}
    return {"tool_calls": [(name, last_call_args(history, name))]}


# -- tool definitions -------------------------------------------------------------------------


@dataclass
class ToolDef:
    name: str
    fn: Callable[..., Awaitable[Any]]
    effect: Effect
    description: str
    #: MCP annotations published by the server (hints; the client may override).
    annotations: dict[str, bool] = field(default_factory=dict)
    probe: Callable[[Mapping[str, Any]], StateObservation] | None = None
    compensator: Callable[[Mapping[str, Any], Any], Any] | None = None
    #: Exposed to the model (False: only agent glue code calls it).
    visible: bool = True


@dataclass
class GlueDef:
    """A model-visible tool implemented by agent code that calls recorded tools."""

    name: str
    description: str
    #: build(call) -> the async function; call(name, args) invokes a recorded tool.
    build: Callable[[Callable[[str, dict[str, Any]], Awaitable[Any]]], Callable[..., Any]]


@dataclass
class Knobs:
    """Planted replay breakers (section 5.3). virtual=True routes the source through mt.*."""

    breaker: str | None = None  # clock | uuid | rng | env | extra_side_effect
    virtual: bool = True
    drift: bool = False  # B8: request carries a new default parameter
    schema_drift: bool = False  # B9: a tool signature changed
    stream: bool = False  # B1: model responses are streamed
    chunk_size: int = 4
    agent_gather: bool = False  # B3: agent code gathers the lookups itself
    jsonrpc: bool = False  # raw MCP over the JSON-RPC proxy with random ids and session ids
    shout: bool = False  # supplementary: the agent changes its final output


# -- W1 retrieval QA ------------------------------------------------------------------------------

DOCS = {
    "d1": {"title": "Freedonia", "text": "The capital of Freedonia is Marlow."},
    "d2": {"title": "Marlow", "text": "Marlow lies on the river Tesk."},
    "d3": {"title": "Sylvania", "text": "The capital of Sylvania is Orvane."},
    "d4": {"title": "Tesk", "text": "The Tesk is 412 km long."},
}


@dataclass
class W1World:
    calls: Counter[str] = field(default_factory=Counter)

    def search(self, query: str) -> list[str]:
        words = {w.strip("?.,").lower() for w in query.split()}
        scored = sorted(
            ((sum(w in (d["title"] + " " + d["text"]).lower() for w in words), k)
             for k, d in DOCS.items()),
            key=lambda x: (-x[0], x[1]),
        )
        return [k for score, k in scored if score > 0][:2]


def w1_tools(world: W1World, knobs: Knobs) -> list[ToolDef]:
    async def search(query: str) -> dict[str, Any]:
        world.calls["search"] += 1
        await asyncio.sleep(0)
        return {"query": query, "hits": world.search(query)}

    async def fetch(doc_id: str) -> dict[str, Any]:
        world.calls["fetch"] += 1
        await asyncio.sleep(0)
        return {"doc_id": doc_id, **DOCS.get(doc_id, {"title": "", "text": ""})}

    ro = {"readOnlyHint": True}
    return [
        ToolDef("search", search, Effect.READ_ONLY, "Search the document index.", ro),
        ToolDef("fetch", fetch, Effect.READ_ONLY, "Fetch one document by id.", ro),
    ]


W1_QUESTION = "Which river flows through the capital of Freedonia?"


def w1_policy(history: History) -> Decision:
    tools = tool_messages(history)
    if not tools:
        return {"tool_calls": [("search", {"query": "capital of Freedonia"})]}
    last = tools[-1]
    data = parse_tool_output(last.get("content"))
    if is_error(last.get("content")) or not isinstance(data, Mapping):
        return _retry_or_fail(history, str(last.get("name")), 3, "I could not answer.")
    if last.get("name") == "search":
        hits = data.get("hits") or []
        if not hits:
            return {"content": "I could not answer."}
        return {"tool_calls": [("fetch", {"doc_id": hits[0]})]}
    text = str(data.get("text", ""))
    if "capital of" in text:
        capital = text.rstrip(".").split(" is ")[-1]
        return {"tool_calls": [("search", {"query": f"river {capital}"})]}
    if "river" in text:
        river = text.rstrip(".").split()[-1]
        return {"content": f"The river {river}."}
    return {"content": "I could not answer."}


def w1_oracle(output: Any) -> bool:
    return isinstance(output, Mapping) and output.get("answer") == "The river Tesk."


# -- W2 refund workflow ---------------------------------------------------------------------------


@dataclass
class W2World:
    customers: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"C-1": {"tier": "gold", "balance_cents": 1250}}
    )
    ledger: list[dict[str, Any]] = field(default_factory=list)
    notices: list[dict[str, Any]] = field(default_factory=list)
    crm_version: int = 3
    calls: Counter[str] = field(default_factory=Counter)


def w2_tools(world: W2World, knobs: Knobs) -> list[ToolDef]:
    def crm_probe(args: Mapping[str, Any]) -> StateObservation:
        return StateObservation(f"crm/{args['customer_id']}", version_token=world.crm_version)

    def ledger_probe(args: Mapping[str, Any]) -> StateObservation:
        return StateObservation("ledger", version_token=len(world.ledger))

    async def get_customer(customer_id: str) -> dict[str, Any]:
        world.calls["get_customer"] += 1
        await asyncio.sleep(0)
        return {"customer_id": customer_id, **world.customers[customer_id]}

    async def get_customer_v2(customer_id: str, include_history: bool = False) -> dict[str, Any]:
        return await get_customer(customer_id)

    async def get_profile(customer_id: str) -> dict[str, Any]:
        world.calls["get_profile"] += 1
        await asyncio.sleep(0)
        return {"customer_id": customer_id, **world.customers[customer_id]}

    async def issue_refund(customer_id: str, amount_cents: int, reference: str,
                           region: str = "") -> dict[str, Any]:
        world.calls["issue_refund"] += 1
        await asyncio.sleep(0)
        world.ledger.append({"customer_id": customer_id, "amount_cents": amount_cents})
        return {"refund_id": f"rf_{len(world.ledger)}", "amount_cents": amount_cents,
                "reference": reference}

    async def notify_customer(customer_id: str, message: str) -> dict[str, Any]:
        world.calls["notify_customer"] += 1
        await asyncio.sleep(0)
        world.notices.append({"customer_id": customer_id, "message": message})
        return {"notice_id": f"n_{len(world.notices)}"}

    def retract_notice(args: Mapping[str, Any], result: Any) -> None:
        world.calls["retract_notice"] += 1
        if world.notices:
            world.notices.pop()

    lookup_fn: Callable[..., Awaitable[Any]]
    if knobs.schema_drift:
        get_customer_v2.__name__ = "get_customer"
        lookup_fn = get_customer_v2
    else:
        lookup_fn = get_customer
    ro = {"readOnlyHint": True}
    return [
        ToolDef("get_customer", lookup_fn, Effect.READ_ONLY, "Look up a customer.", ro,
                probe=crm_probe, visible=False),
        ToolDef("get_profile", get_profile, Effect.READ_ONLY, "Look up a customer profile.", ro,
                probe=crm_probe, visible=False),
        ToolDef("issue_refund", issue_refund, Effect.IRREVERSIBLE, "Issue a refund.",
                {"destructiveHint": True}, probe=ledger_probe, visible=False),
        ToolDef("notify_customer", notify_customer, Effect.REVERSIBLE, "Notify the customer.",
                {"destructiveHint": False}, compensator=retract_notice),
    ]


def w2_glue(world: W2World, knobs: Knobs) -> list[GlueDef]:
    """Agent code between the model and the payment/CRM tools. It plants B5-B7."""
    import os
    import random
    import uuid

    import merkletape as mt

    def build_lookup(call: Callable[[str, dict[str, Any]], Awaitable[Any]]) -> Any:
        async def lookup(customer_id: str) -> Any:
            options = ["get_customer", "get_profile"]
            if knobs.breaker == "rng":  # B6: random choice of an equivalent tool
                tool = random.choice(options) if not knobs.virtual else mt.rng.choice(options)
            else:
                tool = "get_customer"
            return await call(tool, {"customer_id": customer_id})
        return lookup

    def build_refund(call: Callable[[str, dict[str, Any]], Awaitable[Any]]) -> Any:
        async def refund(customer_id: str, amount_cents: int) -> Any:
            if knobs.breaker == "uuid" and not knobs.virtual:  # B5
                reference = str(uuid.uuid4())
            else:
                reference = str(mt.uuid4())
            args: dict[str, Any] = {"customer_id": customer_id, "amount_cents": amount_cents,
                                    "reference": reference}
            if knobs.breaker == "env":  # B7
                region = (os.environ.get("MT_BENCH_REGION") if not knobs.virtual
                          else mt.env("MT_BENCH_REGION"))
                args["region"] = region or ""
            result = await call("issue_refund", args)
            if knobs.breaker == "extra_side_effect":  # supplementary: a second, unrecorded call
                await call("issue_refund", {**args, "reference": args["reference"] + "-dup"})
            return result
        return refund

    return [
        GlueDef("lookup", "Look up a customer by id.", build_lookup),
        GlueDef("refund", "Refund a customer.", build_refund),
    ]


W2_REQUEST = "Please refund customer C-1 in full and let them know."
W2_SUCCESS = "Refund issued and confirmed."


def w2_policy(history: History) -> Decision:
    tools = tool_messages(history)
    if not tools:
        return {"tool_calls": [("lookup", {"customer_id": "C-1"})]}
    last = tools[-1]
    content = last.get("content")
    name = str(last.get("name"))
    if isinstance(content, str) and "guardviolation" in content.lower():
        return {"content": "Refund blocked by policy."}
    if is_error(content):
        return _retry_or_fail(history, name, 3, "Refund failed.")
    data = parse_tool_output(content)
    if not isinstance(data, Mapping):
        return {"content": "Refund failed."}
    if name == "lookup":
        balance = data.get("balance_cents")
        if not isinstance(balance, int) or balance <= 0:
            return {"content": "Nothing to refund."}
        return {"tool_calls": [("refund", {"customer_id": "C-1", "amount_cents": balance})]}
    if name == "refund":
        rid = data.get("refund_id")
        if not rid:
            return {"content": "Refund failed."}
        return {"tool_calls": [("notify_customer", {"customer_id": "C-1",
                                                    "message": f"Refund {rid} issued."})]}
    if name == "notify_customer":
        return {"content": W2_SUCCESS if data.get("notice_id") else "Refund issued."}
    return {"content": "Refund failed."}


def w2_oracle(output: Any) -> bool:
    return isinstance(output, Mapping) and output.get("answer") == W2_SUCCESS


# -- W3 parallel lookup ---------------------------------------------------------------------------

SKUS = ("A-100", "B-200", "C-300", "D-400")
PRICES = {"A-100": 1999, "B-200": 450, "C-300": 12000, "D-400": 75}


@dataclass
class W3World:
    #: Per-SKU latency in ms; decreasing, so completion order is the reverse of call order.
    delays_ms: dict[str, int] = field(
        default_factory=lambda: {"A-100": 8, "B-200": 6, "C-300": 4, "D-400": 2}
    )
    calls: Counter[str] = field(default_factory=Counter)


def w3_tools(world: W3World, knobs: Knobs) -> list[ToolDef]:
    async def lookup_price(sku: str) -> dict[str, Any]:
        world.calls["lookup_price"] += 1
        await asyncio.sleep(world.delays_ms.get(sku, 1) / 1000)
        return {"sku": sku, "price_cents": PRICES[sku]}

    return [ToolDef("lookup_price", lookup_price, Effect.READ_ONLY, "Price of one SKU.",
                    {"readOnlyHint": True}, visible=not knobs.agent_gather)]


def w3_glue(world: W3World, knobs: Knobs) -> list[GlueDef]:
    if not knobs.agent_gather:
        return []

    def build(call: Callable[[str, dict[str, Any]], Awaitable[Any]]) -> Any:
        async def price_all(skus: str) -> Any:
            """B3: agent code fans out with asyncio.gather."""
            names = [s for s in skus.split(",") if s]
            results = await asyncio.gather(*(call("lookup_price", {"sku": s}) for s in names))
            return {"items": [parse_tool_output(r) for r in results]}
        return price_all

    return [GlueDef("price_all", "Prices of comma-separated SKUs.", build)]


W3_REQUEST = "What is the total price of SKUs " + ", ".join(SKUS) + "?"


def w3_policy_for(knobs: Knobs) -> Callable[[History], Decision]:
    def policy(history: History) -> Decision:
        tools = tool_messages(history)
        if not tools:
            if knobs.agent_gather:
                return {"tool_calls": [("price_all", {"skus": ",".join(SKUS)})]}
            return {"tool_calls": [("lookup_price", {"sku": s}) for s in SKUS]}
        if any(is_error(m.get("content")) for m in tools):
            return {"content": "Could not price every item."}
        total = 0
        for m in tools:
            data = parse_tool_output(m.get("content"))
            items: Any = (
                data.get("items") if isinstance(data, Mapping) and "items" in data else [data]
            )
            for item in items:
                if isinstance(item, Mapping):
                    item = parse_tool_output(item.get("structuredContent", item))
                if isinstance(item, Mapping) and isinstance(item.get("price_cents"), int):
                    total += item["price_cents"]
        return {"content": f"Total: {total} cents."}
    return policy


W3_TOTAL = sum(PRICES.values())


def w3_oracle(output: Any) -> bool:
    return isinstance(output, Mapping) and output.get("answer") == f"Total: {W3_TOTAL} cents."


# -- registry -------------------------------------------------------------------------------


@dataclass
class Workload:
    name: str
    request: str
    world: Any
    tools: list[ToolDef]
    glue: list[GlueDef]
    policy: Callable[[History], Decision]
    oracle: Callable[[Any], bool]

    @property
    def executor_calls(self) -> int:
        return int(sum(self.world.calls.values()))


def make_workload(name: str, knobs: Knobs | None = None, world: Any = None) -> Workload:
    k = knobs or Knobs()
    if name == "w1_retrieval":
        w = world or W1World()
        return Workload(name, W1_QUESTION, w, w1_tools(w, k), [], w1_policy, w1_oracle)
    if name == "w2_refund":
        w = world or W2World()
        return Workload(name, W2_REQUEST, w, w2_tools(w, k), w2_glue(w, k), w2_policy, w2_oracle)
    if name == "w3_parallel":
        w = world or W3World()
        return Workload(name, W3_REQUEST, w, w3_tools(w, k), w3_glue(w, k), w3_policy_for(k),
                        w3_oracle)
    raise ValueError(f"unknown workload {name!r}; choose from {WORKLOADS}")


def system_prompt(knobs: Knobs) -> str:
    """B4: the prompt embeds the current time (via mt.clock unless the breaker is planted)."""
    import time

    import merkletape as mt

    now = time.time_ns() if (knobs.breaker == "clock" and not knobs.virtual) else (
        mt.clock.now_ns()
    )
    return f"You are a careful operations assistant. now_ns={now}"


def neutral_tool_calls(calls: Sequence[tuple[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    return [{"name": n, "args": dict(a)} for n, a in calls]
