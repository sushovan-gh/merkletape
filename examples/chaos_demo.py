"""Fork, diff, side-effect guard, LIVE_SHADOW and a paired chaos sweep, fully offline.

The model is a scripted fake client and the tools touch an in-memory "world", so no API key or
network access is needed:

    python examples/chaos_demo.py            # writes a bundle into a fresh temp directory
    python examples/chaos_demo.py out-dir    # or into out-dir/refund.mtape (must not exist)

The same agent and oracle work with the CLI, for example:

    merkletape chaos out-dir/refund.mtape --agent examples/chaos_demo.py:agent \
        --oracle examples/chaos_demo.py:oracle --sweep -n 20 --run <run_id>
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import merkletape as mt
from merkletape import Effect, RecordedToolError, StateObservation
from merkletape.chaos import FAULT_TYPES, Plan, run_experiment, tool_boundaries
from merkletape.core.signing import HAVE_CRYPTO
from merkletape.core.verify import lineage_events
from merkletape.testing import ScriptedChatClient

# The external world. Every real executor invocation is counted.
WORLD: dict[str, Any] = {}
EXECUTOR_CALLS: Counter[str] = Counter()
RETRYABLE = {"TimeoutError", "RateLimitError", "HTTPError"}


def reset_world() -> None:
    WORLD.clear()
    WORLD.update({"customers": {"C-1": {"tier": "gold", "balance_cents": 1250}},
                  "crm_version": 1, "ledger": []})
    EXECUTOR_CALLS.clear()


reset_world()


def policy(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The scripted model: look up, refund the balance, then confirm the balance is zero."""
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        customer_id = json.loads(messages[-1]["content"])["customer_id"]
        return {"tool_calls": [("get_customer", {"customer_id": customer_id})]}
    last = json.loads(tool_msgs[-1]["content"])
    if not isinstance(last, dict):
        last = {"error": "unreadable tool output"}
    if len(tool_msgs) == 1:
        if "error" in last:
            return {"content": "Could not look up the customer."}
        if last.get("tier") != "gold":
            return {"content": "Not eligible for a refund."}
        if not isinstance(last.get("balance_cents"), int):
            return {"content": "Cannot determine the refund amount."}
        return {"tool_calls": [("issue_refund", {"customer_id": "C-1",
                                                  "amount_cents": last["balance_cents"]})]}
    if len(tool_msgs) == 2:
        if "error" in last:
            return {"content": "Refund failed."}
        return {"tool_calls": [("get_customer", {"customer_id": "C-1"})]}
    if "error" in last:
        return {"content": "Refund issued; confirmation unavailable."}
    if last.get("balance_cents") == 0:
        return {"content": "Refund issued and confirmed."}
    return {"content": "Refund issued but the balance has not updated."}


def agent(rt: mt.Session, task_input: Any) -> Any:
    llm = rt.wrap_llm(ScriptedChatClient(policy))

    def crm_probe(a: Mapping[str, Any]) -> StateObservation:
        return StateObservation(f"crm/{a['customer_id']}", version_token=WORLD["crm_version"])

    def ledger_probe(a: Mapping[str, Any]) -> StateObservation:
        return StateObservation("ledger", version_token=len(WORLD["ledger"]))

    @rt.tool(effect=Effect.READ_ONLY, state_probe=crm_probe)
    def get_customer(customer_id: str) -> dict[str, Any]:
        EXECUTOR_CALLS["get_customer"] += 1
        return dict(WORLD["customers"][customer_id])

    @rt.tool(effect=Effect.IRREVERSIBLE, state_probe=ledger_probe)
    def issue_refund(customer_id: str, amount_cents: int, reference: str) -> dict[str, Any]:
        EXECUTOR_CALLS["issue_refund"] += 1
        WORLD["ledger"].append({"customer_id": customer_id, "amount_cents": amount_cents})
        WORLD["customers"][customer_id]["balance_cents"] -= amount_cents
        WORLD["crm_version"] += 1
        return {"refund_id": f"rf_{len(WORLD['ledger'])}", "reference": reference}

    tools = {"get_customer": get_customer, "issue_refund": issue_refund}

    def call(name: str, args: dict[str, Any]) -> Any:
        for attempt in range(3):  # retry transient failures; the arguments are reused verbatim
            try:
                return tools[name](**args)
            except RecordedToolError as exc:
                if exc.error_type in RETRYABLE and attempt < 2:
                    continue
                return {"error": f"{exc.error_type}: {exc}"}
            except (TimeoutError, mt.GuardViolation) as exc:
                if isinstance(exc, TimeoutError) and attempt < 2:
                    continue
                return {"error": f"{type(exc).__name__}: {exc}"}
        return {"error": "retries exhausted"}

    messages: list[Any] = [
        {"role": "system", "content": f"Refund assistant. now_ns={mt.clock.now_ns()}"},
        {"role": "user", "content": json.dumps(task_input)},
    ]
    for _ in range(8):
        msg = llm.chat.completions.create(model="scripted-1", messages=messages).choices[0].message
        messages.append(msg)
        if not msg.get("tool_calls"):
            return {"answer": msg.content}
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            if tc.function.name == "issue_refund":
                args["reference"] = str(mt.uuid4())
            result = call(tc.function.name, args)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, sort_keys=True)})
    return {"answer": None}


def oracle(run_end: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> bool:
    """Task success: the refund was issued and confirmed."""
    output = run_end.get("output") or {}
    return run_end.get("status") == "success" and (
        output.get("answer") == "Refund issued and confirmed."
    )


def main(argv: Sequence[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path(tempfile.mkdtemp(prefix="merkletape-demo-"))
    bundle_path = out / "refund.mtape"
    if bundle_path.exists():
        print(f"{bundle_path} already exists; choose another directory", file=sys.stderr)
        return 2
    key = mt.keys.generate() if HAVE_CRYPTO else None

    print("1) record")
    reset_world()
    rec = mt.run(bundle_path, agent, {"customer_id": "C-1"}, signing_key=key)
    run_id = rec.run_id
    bundle = mt.open_bundle(bundle_path)
    print(f"   run {run_id}: {rec.output}  [{mt.verify_run(bundle, run_id).summary()}]")

    print("2) offline replay")
    EXECUTOR_CALLS.clear()
    rp = mt.replay(bundle_path, agent, run_id=run_id)
    print(f"   verdict {rp.certificate.data['verdict']}, real executor calls: "
          f"{dict(EXECUTOR_CALLS) or 'none'}")

    print("3) fork: what if the CRM had returned a different balance?")
    events = lineage_events(bundle, run_id)
    boundary = tool_boundaries(events)[0]
    child = mt.fork(
        bundle_path, agent, at=boundary.result_seq, run_id=run_id, signing_key=key,
        intervention=mt.Intervention("tool_result", (("/payload/result/balance_cents", 5000),)),
    )
    print(f"   child {child.run_id}: {child.output}; "
          f"verify: {mt.verify_run(bundle, child.run_id).summary()}")
    print(f"   real issue_refund executions during the fork: {EXECUTOR_CALLS['issue_refund']}")
    report = mt.diff_runs(bundle, run_id, child.run_id)
    print("\n".join("   " + line for line in report.render_text().splitlines()))

    print("4) live shadow after the CRM changed outside the agent")
    WORLD["crm_version"] += 1
    EXECUTOR_CALLS.clear()
    sh = mt.shadow(bundle_path, agent, run_id=run_id, signing_key=key)
    div = sh.certificate.data["divergence"] or {}
    print(f"   verdict {sh.certificate.data['verdict']} {div.get('divergence_reason', '')}, "
          f"stale-state flags {sh.guard['stale_state_flags']}, real executor calls "
          f"{dict(EXECUTOR_CALLS)}")

    print("5) paired chaos sweep (7 fault types x every tool boundary)")
    plan = Plan.sweep(FAULT_TYPES, trials=20, seed=7, bootstrap_resamples=2000,
                      name="refund-sweep")
    EXECUTOR_CALLS.clear()
    exp = run_experiment(bundle_path, agent, plan, run_id=run_id, oracle=oracle,
                         signing_key=key)
    print(exp.render_table())
    print(f"   real issue_refund executions during the sweep: {EXECUTOR_CALLS['issue_refund']}")
    print(f"   raw outcomes: {exp.results_path}")
    print(f"bundle: {bundle_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
