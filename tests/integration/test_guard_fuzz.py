"""Property test: the real IRREVERSIBLE (and undeclared) executors run zero times in every
replay mode, for random tool schedules, fork points and guard opt-ins (M3 exit criterion)."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import merkletape as mt
from guard_agents import TOOLS, SWorld, make_schedule_agent
from merkletape import ForkError, GuardPolicy
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import lineage_events

ops = st.lists(st.tuples(st.sampled_from(TOOLS), st.integers(0, 2)), max_size=6)
opt_ins = st.fixed_dictionaries({
    "live_reads": st.booleans(),
    "allow": st.sets(st.sampled_from(TOOLS)),
    "compensate": st.booleans(),
    "sandbox": st.booleans(),
    "simulate": st.sets(st.sampled_from(TOOLS)),
    "policy": st.sampled_from(["recorded_then_live", "live"]),
})


def _policy(o: dict[str, Any], world: SWorld) -> GuardPolicy:
    return GuardPolicy(
        live_reads=o["live_reads"],
        allow_live=frozenset(o["allow"]),
        compensators={"rev": lambda a, r: world.compensated.append(r)} if o["compensate"] else {},
        sandboxes={"rev": nullcontext} if o["sandbox"] else {},
        simulators={t: (lambda a: {"simulated": True}) for t in o["simulate"]},
    )


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(rec=ops, alt=ops, cut=st.integers(0, 6), o=opt_ins, change_state=st.booleans())
def test_irreversible_executor_never_called_outside_record(
    tmp_path_factory: Any, rec: list[tuple[str, int]], alt: list[tuple[str, int]], cut: int,
    o: dict[str, Any], change_state: bool,
) -> None:
    path: Path = tmp_path_factory.mktemp("fuzz") / "b.mtape"
    world = SWorld()
    res = mt.run(path, make_schedule_agent(world, rec), None)
    world.calls.clear()
    if change_state:
        world.version += 1

    # OFFLINE_REPLAY with a (possibly) different schedule.
    mt.replay(path, make_schedule_agent(world, alt), run_id=res.run_id, store=False)

    # HYBRID_FORK: follow the recording up to op @cut, then the alternative schedule.
    cut = min(cut, len(rec))
    lineage = lineage_events(open_bundle(path), res.run_id)
    calls = [e["seq"] for e in lineage if e["event_type"] == "TOOL_CALL"]
    at = calls[cut] if cut < len(rec) else lineage[-1]["seq"]
    try:
        mt.fork(path, make_schedule_agent(world, rec[:cut] + alt), at=at, run_id=res.run_id,
                policy=_policy(o, world), llm_policy=o["policy"])
    except ForkError:
        pass

    # LIVE_SHADOW with the alternative schedule.
    mt.shadow(path, make_schedule_agent(world, alt), run_id=res.run_id,
              policy=_policy(o, world), store=False)

    assert world.calls["irr"] == 0
    assert world.calls["unk"] == 0
