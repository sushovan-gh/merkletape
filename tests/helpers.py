"""Shared test helpers: deterministic sample traces and line-level tampering utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from merkletape.core import signing
from merkletape.core.canonical import canonicalize, decode_int, loads
from merkletape.core.events import attach_obs, make_actor
from merkletape.core.hashing import ZERO_DIGEST, event_hash, payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.store.bundle import DirBundle, create_bundle
from merkletape.core.store.writer import RunWriter

requires_crypto = pytest.mark.skipif(not signing.HAVE_CRYPTO, reason="needs merkletape[signing]")

# RFC 8032 section 7.1, TEST 1.
RFC8032_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
RFC8032_PUBLIC = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
RFC8032_SIG_EMPTY = bytes.fromhex(
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
)

SAMPLE_RUN_ID = "r_00000000000000a1"


def rfc_key() -> signing.SigningKey:
    return signing.from_seed(RFC8032_SEED)


def build_sample_run(
    path: Path,
    *,
    key: signing.SigningKey | None = None,
    run_id: str = SAMPLE_RUN_ID,
) -> tuple[DirBundle, dict[str, Any]]:
    """A 7-event run: RUN_START, LLM_REQUEST/RESPONSE, TOOL_CALL/RESULT, CLOCK_READ, RUN_END."""
    bundle = create_bundle(path)
    w = RunWriter(bundle, run_id)
    run = make_actor("runtime", "run")
    w.append("RUN_START", {"agent": {"name": "demo", "entrypoint": "demo:agent"},
                           "config_digest": payload_digest({}), "task_input": {"q": "refund?"},
                           "adapter": "core", "mode": "RECORD"}, run)
    llm = make_actor("llm", "scripted:fake-1", "c_0001")
    req = w.append("LLM_REQUEST", {"provider": "scripted", "model": "fake-1",
                                   "params": {"temperature_ppm": 0},
                                   "messages": [{"role": "user", "content": "refund?"}]}, llm)
    tool_call = {"name": "get_customer", "arguments": "{\"customer_id\":\"C-1\"}"}
    message = {"role": "assistant", "content_parts": [], "tool_calls": [tool_call]}
    w.append("LLM_RESPONSE", {"finish_reason": "tool_calls", "message": message,
                              "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
             llm, causal_refs=[req["event_hash"]], duration_ns=1500)
    tool = make_actor("tool", "get_customer", "c_0002")
    call = w.append("TOOL_CALL", {"tool": "get_customer", "args": {"customer_id": "C-1"},
                                  "tool_schema_digest": payload_digest({"name": "get_customer"})},
                    tool, side_effect_class="READ_ONLY")
    w.append("TOOL_RESULT", {"status": "ok", "result": {"tier": "gold", "balance_cents": 1250}},
             tool, side_effect_class="READ_ONLY", causal_refs=[call["event_hash"]], duration_ns=900)
    w.append("CLOCK_READ", {"source": "wall", "value_ns": {"$int": "1797537362000000000"}},
             make_actor("runtime", "clock.wall"))
    w.append("RUN_END", {"status": "success", "output": {"answer": "eligible"},
                         "counts": {"events": 7, "llm_calls": 1, "tool_calls": 1}}, run)
    manifest = w.finalize(
        environment_fingerprint=environment_fingerprint(),
        effect_policy_digest=payload_digest({"get_customer": "READ_ONLY"}),
        signing_key=key,
    )
    return bundle, manifest


def events_file(bundle: DirBundle, run_id: str = SAMPLE_RUN_ID) -> Path:
    return bundle.events_path(run_id)


def manifest_file(bundle: DirBundle, run_id: str = SAMPLE_RUN_ID) -> Path:
    return bundle.path / "runs" / run_id / "manifest.json"


def read_lines(bundle: DirBundle, run_id: str = SAMPLE_RUN_ID) -> list[bytes]:
    return events_file(bundle, run_id).read_bytes().splitlines()


def write_lines(bundle: DirBundle, lines: list[bytes], run_id: str = SAMPLE_RUN_ID) -> None:
    events_file(bundle, run_id).write_bytes(b"".join(line + b"\n" for line in lines))


def edit_event(
    bundle: DirBundle, idx: int, fn: Callable[[dict[str, Any]], None], run_id: str = SAMPLE_RUN_ID
) -> None:
    lines = read_lines(bundle, run_id)
    env = loads(lines[idx])
    fn(env)
    lines[idx] = canonicalize(env)
    write_lines(bundle, lines, run_id)


def edit_manifest(
    bundle: DirBundle, fn: Callable[[dict[str, Any]], None], run_id: str = SAMPLE_RUN_ID
) -> None:
    path = manifest_file(bundle, run_id)
    m = loads(path.read_bytes())
    fn(m)
    path.write_bytes(canonicalize(m) + b"\n")


def rechain(envs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute every digest, hash and obs link (models a forger with full write access)."""
    prev = envs[0]["parent_event_hash"] if envs and envs[0]["fork_origin"] else ZERO_DIGEST
    prev_obs = ZERO_DIGEST
    out = []
    for env in envs:
        env = dict(env)
        env["parent_event_hash"] = prev
        env["payload_digest"] = payload_digest(env["payload"])
        env["event_hash"] = event_hash(env)
        obs = {k: decode_int(v) for k, v in env["obs"].items() if k != "obs_hash"}
        env.pop("obs")
        attach_obs(env, prev_obs, **obs)
        prev, prev_obs = env["event_hash"], env["obs"]["obs_hash"]
        out.append(env)
    return out
