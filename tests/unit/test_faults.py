"""The seven tool-boundary faults: behaviour, determinism given the seed, and purity."""

from __future__ import annotations

import copy
import random
from typing import Any

import pytest

from merkletape.chaos.faults import (
    FAULT_TYPES,
    FaultContext,
    FaultNotApplicable,
    FaultSpec,
    apply_fault,
)

RECORDED: dict[str, Any] = {
    "status": "ok",
    "result": {"customer_id": "C-1", "tier": "gold", "balance_cents": 1250,
               "orders": [{"id": "o1"}, {"id": "o2"}, {"id": "o3"}, {"id": "o4"}]},
    "state_after": {"probe": "crm", "scope": "crm/C-1", "digest": "sha256:" + "a" * 64},
}
OLDER = {"status": "ok", "result": {"customer_id": "C-1", "tier": "silver", "balance_cents": 7}}
CTX = FaultContext("get_customer", history=[OLDER])


def run(fault_type: str, seed: int = 1, **params: Any) -> Any:
    rec = copy.deepcopy(RECORDED)
    out = apply_fault(FaultSpec(fault_type, params), rec, random.Random(seed), CTX)
    assert rec == RECORDED  # pure: the recorded payload is never mutated
    return out


@pytest.mark.parametrize("fault_type", FAULT_TYPES)
def test_every_fault_is_deterministic_given_the_seed(fault_type: str) -> None:
    for seed in range(5):
        a, b = run(fault_type, seed), run(fault_type, seed)
        assert a == b


def test_latency_spike_keeps_the_result_and_reports_the_delay() -> None:
    out = run("LATENCY_SPIKE", delay_ms=200, jitter_ms=50)
    assert out.payload == RECORDED
    assert 200_000_000 <= out.delay_ns <= 250_000_000
    assert out.detail["delay_ms"] * 1_000_000 == out.delay_ns


def test_timeout_variants() -> None:
    out = run("TIMEOUT", after_ms=1000)
    assert out.payload["status"] == "error" and out.payload["error"]["type"] == "TimeoutError"
    assert out.delay_ns == 1_000_000_000
    out = run("TIMEOUT", error="http_504")
    assert out.payload["error"]["http_status"] == 504


def test_partial_failure_modes() -> None:
    err = run("PARTIAL_FAILURE", mode="http_5xx", status=502).payload["error"]
    assert err["http_status"] == 502
    trunc = run("PARTIAL_FAILURE", mode="truncate", keep_ppm=500_000).payload["result"]
    assert set(trunc) == {"balance_cents", "customer_id"}  # first half of the sorted keys
    part = run("PARTIAL_FAILURE", mode="partial_list", keep_ppm=500_000).payload["result"]
    assert part["orders"] == [{"id": "o1"}, {"id": "o2"}]
    assert part["tier"] == "gold"


def test_malformed_payload_modes() -> None:
    bad = run("MALFORMED_PAYLOAD", mode="invalid_json").payload["result"]
    assert isinstance(bad, str) and bad.startswith("{")
    dropped = run("MALFORMED_PAYLOAD", mode="drop_required", path="tier")
    assert "tier" not in dropped.payload["result"] and dropped.detail["dropped"] == "tier"
    flipped = run("MALFORMED_PAYLOAD", mode="type_flip", path="/balance_cents")
    assert flipped.payload["result"]["balance_cents"] == "1250"
    extra = run("MALFORMED_PAYLOAD", mode="extra_field").payload["result"]
    assert "_unexpected" in extra


def test_stale_data_serves_an_older_recorded_result() -> None:
    out = run("STALE_DATA")
    assert out.payload["result"] == OLDER["result"]
    assert out.payload["state_after"] == RECORDED["state_after"]
    with pytest.raises(FaultNotApplicable):
        run("STALE_DATA", **{"from": "age_steps:2"})
    with pytest.raises(FaultNotApplicable):
        apply_fault(FaultSpec("STALE_DATA"), RECORDED, random.Random(0), FaultContext("t"))


def test_rate_limit_burst() -> None:
    out = run("RATE_LIMIT", retry_after_s=7, burst=3)
    err = out.payload["error"]
    assert (err["http_status"], err["retry_after_s"]) == (429, 7)
    assert out.extra_failures == 2


def test_silent_corruption_stays_well_formed() -> None:
    num = run("SILENT_CORRUPTION", mode="numeric_perturb", magnitude_ppm=100_000)
    assert num.payload["status"] == "ok"
    assert num.payload["result"]["balance_cents"] in (1250 - 125, 1250 + 125)
    off = run("SILENT_CORRUPTION", mode="off_by_one").payload["result"]["balance_cents"]
    assert off in (1249, 1251)
    swap = run("SILENT_CORRUPTION", mode="entity_swap")
    assert sorted(_strings(swap.payload["result"])) == sorted(_strings(RECORDED["result"]))
    assert swap.payload["result"] != RECORDED["result"]


def _strings(v: Any) -> list[str]:
    if isinstance(v, dict):
        return [s for x in v.values() for s in _strings(x)]
    if isinstance(v, list):
        return [s for x in v for s in _strings(x)]
    return [v] if isinstance(v, str) else []


def test_not_applicable_and_validation() -> None:
    err = {"status": "error", "error": {"type": "X", "message": "m"}}
    with pytest.raises(FaultNotApplicable):
        apply_fault(FaultSpec("SILENT_CORRUPTION"), err, random.Random(0))
    with pytest.raises(FaultNotApplicable):
        apply_fault(FaultSpec("SILENT_CORRUPTION"), {"status": "ok", "result": {"a": "x"}},
                    random.Random(0))
    with pytest.raises(ValueError):
        FaultSpec("LATENCY_SPIKE", {"delay_ms": 1.5})  # floats are not allowed in plans
    with pytest.raises(ValueError):
        FaultSpec("NOT_A_FAULT")
    with pytest.raises(ValueError):
        FaultSpec("PARTIAL_FAILURE", {"mode": "explode"})
    assert FaultSpec("TIMEOUT").params == {"after_ms": 30000, "error": "TimeoutError"}
