"""Merkletape: verifiable deterministic replay for tool-using LLM agents.

    import merkletape as mt

    result = mt.run("runs/demo.mtape", agent, task_input, signing_key=mt.keys.load(path))
    check = mt.replay("runs/demo.mtape", agent)     # offline, no live model or tool calls
    assert check.certificate.verdict == "MATCH"

    child = mt.fork("runs/demo.mtape", agent, at=5,
                    intervention=mt.Intervention("tool_result", (("/payload/result", {...}),)))
    print(mt.diff_runs(mt.open_bundle("runs/demo.mtape"), run_id, child.run_id).render_text())
"""

from merkletape._version import __version__
from merkletape.core import signing as keys
from merkletape.core.certificate import (
    CertVerdict,
    DivergenceReason,
    ReplayCertificate,
    verify_certificate,
)
from merkletape.core.events import Effect
from merkletape.core.store.bundle import open_bundle, pack, unpack
from merkletape.core.verify import Verdict, verify_run
from merkletape.runtime.diff import DiffReport, diff_runs
from merkletape.runtime.forker import ForkResult, fork
from merkletape.runtime.guard import GuardPolicy, GuardViolation, StalePolicy
from merkletape.runtime.guarded import ForkError, Intervention
from merkletape.runtime.nondet import (
    BoundaryGuard,
    UnrecordedNondeterminismError,
    clock,
    env,
    rng,
    uuid4,
)
from merkletape.runtime.recorder import Recorder, RunResult, record, run
from merkletape.runtime.replayer import Replayer, ReplayResult, replay
from merkletape.runtime.session import RecordedToolError, Session
from merkletape.runtime.shadow import ShadowResult, shadow
from merkletape.runtime.state import StaleStateError, StateObservation

__all__ = [
    "BoundaryGuard",
    "CertVerdict",
    "DiffReport",
    "DivergenceReason",
    "Effect",
    "ForkError",
    "ForkResult",
    "GuardPolicy",
    "GuardViolation",
    "Intervention",
    "RecordedToolError",
    "Recorder",
    "ReplayCertificate",
    "ReplayResult",
    "Replayer",
    "RunResult",
    "Session",
    "ShadowResult",
    "StalePolicy",
    "StaleStateError",
    "StateObservation",
    "UnrecordedNondeterminismError",
    "Verdict",
    "__version__",
    "clock",
    "diff_runs",
    "env",
    "fork",
    "keys",
    "open_bundle",
    "pack",
    "record",
    "replay",
    "rng",
    "run",
    "shadow",
    "unpack",
    "uuid4",
    "verify_certificate",
    "verify_run",
]
