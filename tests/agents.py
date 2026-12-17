"""Configurable refund-workflow agent used by the record/replay tests.

Every knob plants one specific, known replay breaker so that tests can assert the exact seq and
divergence reason (docs/architecture.md section 5.3).
"""

from __future__ import annotations

import json
import os
import random
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import merkletape as mt
from merkletape import Effect, StateObservation
from merkletape.testing import ScriptedChatClient


@dataclass
class World:
    """External world: counts every real executor and model invocation."""

    customers: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"C-1": {"tier": "gold", "balance_cents": 1250}}
    )
    ledger: list[dict[str, Any]] = field(default_factory=list)
    crm_version: int = 3
    executor_calls: Counter[str] = field(default_factory=Counter)
    llm: ScriptedChatClient | None = None


@dataclass
class Knobs:
    breaker: str | None = None  # "clock" | "uuid" | "rng" | "env"
    virtual: bool = True  # route the breaker's source through mt.* (True) or not (False)
    stop_early: bool = False  # skip the refund call -> MISSING_EVENT
    extra_side_effect: bool = False  # send an unrecorded email -> UNRECORDED_SIDE_EFFECT
    schema_drift: bool = False  # change get_customer's signature -> SDK_DRIFT
    shout: bool = False  # change the final output -> UNKNOWN
    lookup_fails: bool = False  # get_customer raises; the agent handles it


def policy(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        return {"tool_calls": [("get_customer", {"customer_id": "C-1"})]}
    if len(tool_msgs) == 1:
        if "error" in tool_msgs[0]["content"]:
            return {"content": "Could not look up the customer."}
        return {"tool_calls": [("issue_refund", {"customer_id": "C-1", "amount_cents": 1250})]}
    return {"content": "Refund issued."}


def make_agent(world: World, knobs: Knobs | None = None) -> Callable[[mt.Session, Any], Any]:
    k = knobs or Knobs()
    world.llm = ScriptedChatClient(policy)

    def crm_probe(args: Mapping[str, Any]) -> StateObservation:
        return StateObservation(f"crm/{args['customer_id']}", version_token=world.crm_version)

    def ledger_probe(args: Mapping[str, Any]) -> StateObservation:
        return StateObservation("ledger", version_token=len(world.ledger))

    def agent(rt: mt.Session, task_input: Any) -> Any:
        assert world.llm is not None
        llm = rt.wrap_llm(world.llm)

        if k.schema_drift:
            @rt.tool(effect=Effect.READ_ONLY, state_probe=crm_probe, name="get_customer")
            def get_customer(customer_id: str, include_history: bool = False) -> dict[str, Any]:
                world.executor_calls["get_customer"] += 1
                return dict(world.customers[customer_id])
        else:
            @rt.tool(effect=Effect.READ_ONLY, state_probe=crm_probe)
            def get_customer(customer_id: str) -> dict[str, Any]:
                world.executor_calls["get_customer"] += 1
                if k.lookup_fails:
                    raise LookupError(f"customer {customer_id} unavailable")
                return dict(world.customers[customer_id])

        @rt.tool(effect=Effect.READ_ONLY, state_probe=crm_probe)
        def get_profile(customer_id: str) -> dict[str, Any]:
            world.executor_calls["get_profile"] += 1
            return dict(world.customers[customer_id])

        @rt.tool(effect=Effect.IRREVERSIBLE, state_probe=ledger_probe)
        def issue_refund(customer_id: str, amount_cents: int, reference: str,
                         region: str | None = None) -> dict[str, Any]:
            world.executor_calls["issue_refund"] += 1
            world.ledger.append({"customer_id": customer_id, "amount_cents": amount_cents})
            return {"refund_id": f"rf_{len(world.ledger)}", "reference": reference}

        @rt.tool  # undeclared effect class -> IRREVERSIBLE
        def send_email(to: str, body: str) -> dict[str, Any]:
            world.executor_calls["send_email"] += 1
            return {"sent": True}

        # B4: wall clock in the prompt.
        if k.breaker == "clock" and not k.virtual:
            now = time.time_ns()
        else:
            now = mt.clock.now_ns()
        messages: list[Any] = [
            {"role": "system", "content": f"You are a refund assistant. now_ns={now}"},
            {"role": "user", "content": task_input["request"]},
        ]
        lookup_tools = {"get_customer": get_customer, "get_profile": get_profile}
        for _ in range(6):
            resp = llm.chat.completions.create(model="scripted-1", messages=messages,
                                               temperature=0.0, user="volatile-user-tag")
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.get("tool_calls"):
                if k.extra_side_effect:
                    send_email(to="ops@example.com", body="done")
                answer = msg.content.upper() if k.shout else msg.content
                return {"answer": answer}
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                name = tc.function.name
                if name == "get_customer":
                    # B6: random choice between two equivalent lookup tools.
                    options = ["get_customer", "get_profile"]
                    if k.breaker == "rng":
                        chosen = random.choice(options) if not k.virtual else mt.rng.choice(options)
                    else:
                        chosen = "get_customer"
                    try:
                        result: Any = lookup_tools[chosen](**args)
                    except Exception as exc:
                        result = {"error": str(exc)}
                elif name == "issue_refund":
                    if k.stop_early:
                        return {"answer": "stopped"}
                    # B5: UUID in tool args.
                    if k.breaker == "uuid" and not k.virtual:
                        args["reference"] = str(uuid.uuid4())
                    else:
                        args["reference"] = str(mt.uuid4())
                    # B7: environment variable in tool args.
                    if k.breaker == "env":
                        region = (os.environ.get("MT_TEST_REGION") if not k.virtual
                                  else mt.env("MT_TEST_REGION"))
                        args["region"] = region
                    result = issue_refund(**args)
                else:
                    raise AssertionError(name)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, sort_keys=True)})
        return {"answer": None}

    return agent
