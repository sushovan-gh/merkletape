"""Refund workflow agent driven by a scripted fake model (no API key or network needed).

Record, verify and replay it:

    merkletape keys generate -o keys/id_ed25519
    merkletape record -o runs/refund.mtape --key keys/id_ed25519 \
        --agent examples/refund_agent.py:agent --input '{"customer_id": "C-1"}'
    merkletape verify runs/refund.mtape --require-signed
    merkletape replay runs/refund.mtape --agent examples/refund_agent.py:agent \
        --key keys/id_ed25519 --cert runs/refund.cert.json
    merkletape verify-cert runs/refund.cert.json runs/refund.mtape --require-match
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import merkletape as mt
from merkletape import Effect, StateObservation
from merkletape.testing import ScriptedChatClient

CUSTOMERS = {"C-1": {"tier": "gold", "balance_cents": 1250}}
LEDGER: list[dict[str, Any]] = []


def policy(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        customer_id = json.loads(messages[-1]["content"])["customer_id"]
        return {"tool_calls": [("get_customer", {"customer_id": customer_id})]}
    if len(tool_msgs) == 1:
        customer = json.loads(tool_msgs[0]["content"])
        if customer.get("tier") == "gold":
            return {"tool_calls": [("issue_refund", {"customer_id": "C-1",
                                                      "amount_cents": customer["balance_cents"]})]}
        return {"content": "Not eligible for a refund."}
    return {"content": "Refund issued."}


def agent(rt: mt.Session, task_input: Any) -> Any:
    llm = rt.wrap_llm(ScriptedChatClient(policy))

    @rt.tool(effect=Effect.READ_ONLY,
             state_probe=lambda a: StateObservation(f"crm/{a['customer_id']}", version_token=1))
    def get_customer(customer_id: str) -> dict[str, Any]:
        return dict(CUSTOMERS[customer_id])

    @rt.tool(effect=Effect.IRREVERSIBLE,
             state_probe=lambda a: StateObservation("ledger", version_token=len(LEDGER)))
    def issue_refund(customer_id: str, amount_cents: int, reference: str) -> dict[str, Any]:
        LEDGER.append({"customer_id": customer_id, "amount_cents": amount_cents})
        return {"refund_id": f"rf_{len(LEDGER)}", "reference": reference}

    tools = {"get_customer": get_customer, "issue_refund": issue_refund}
    messages: list[Any] = [
        {"role": "system", "content": f"Refund assistant. now_ns={mt.clock.now_ns()}"},
        {"role": "user", "content": json.dumps(task_input)},
    ]
    for _ in range(6):
        msg = llm.chat.completions.create(model="scripted-1", messages=messages).choices[0].message
        messages.append(msg)
        if not msg.get("tool_calls"):
            return {"answer": msg.content}
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            if tc.function.name == "issue_refund":
                args["reference"] = str(mt.uuid4())
            result = tools[tc.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, sort_keys=True)})
    return {"answer": None}
