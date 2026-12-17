"""Merkletape: verifiable deterministic replay for tool-using LLM agents.

    import merkletape as mt

    result = mt.run("runs/demo.mtape", agent, task_input, signing_key=mt.keys.load(path))
    check = mt.replay("runs/demo.mtape", agent)     # offline, no live model or tool calls
    assert check.certificate.verdict == "MATCH"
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
from merkletape.runtime.state import StateObservation

__all__ = [
    "BoundaryGuard",
    "CertVerdict",
    "DivergenceReason",
    "Effect",
    "RecordedToolError",
    "Recorder",
    "ReplayCertificate",
    "ReplayResult",
    "Replayer",
    "RunResult",
    "Session",
    "StateObservation",
    "UnrecordedNondeterminismError",
    "Verdict",
    "__version__",
    "clock",
    "env",
    "keys",
    "open_bundle",
    "pack",
    "record",
    "replay",
    "rng",
    "run",
    "unpack",
    "uuid4",
    "verify_certificate",
    "verify_run",
]
