"""Low-level append-only writer for one run inside a directory bundle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from merkletape.core import _clock
from merkletape.core.events import SCHEMA_VERSION, attach_obs, make_event
from merkletape.core.hashing import ZERO_DIGEST
from merkletape.core.manifest import build_manifest, sign_manifest
from merkletape.core.signing import SigningKey
from merkletape.core.store.bundle import DirBundle
from merkletape.core.store.jsonl import JsonlAppender


class RunWriter:
    """Builds the hash chain and observation chain and appends each envelope as it is made."""

    def __init__(
        self,
        bundle: DirBundle,
        run_id: str,
        *,
        fork_origin: Mapping[str, Any] | None = None,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        if bundle.events_path(run_id).exists():
            raise FileExistsError(f"run {run_id} already exists in {bundle.path}")
        self.bundle = bundle
        self.run_id = run_id
        self.fork_origin = dict(fork_origin) if fork_origin is not None else None
        self.schema_version = schema_version
        self.events: list[dict[str, Any]] = []
        self._prev_obs = ZERO_DIGEST
        self._appender = JsonlAppender(bundle.events_path(run_id))
        if self.fork_origin is not None:
            self._first_seq = int(self.fork_origin["source_seq"]) + 1
            self._first_parent = str(self.fork_origin["source_event_hash"])
        else:
            self._first_seq = 0
            self._first_parent = ZERO_DIGEST

    @property
    def first_seq(self) -> int:
        return self._first_seq

    @property
    def next_seq(self) -> int:
        return self._first_seq + len(self.events)

    @property
    def head_hash(self) -> str:
        return self.events[-1]["event_hash"] if self.events else self._first_parent

    def append(
        self,
        event_type: str,
        payload: Any,
        actor: Mapping[str, Any],
        *,
        side_effect_class: str | None = None,
        causal_refs: Iterable[str] = (),
        duration_ns: int = 0,
        info: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        env = make_event(
            run_id=self.run_id,
            seq=self.next_seq,
            event_type=event_type,
            parent_event_hash=self.head_hash,
            payload=payload,
            actor=actor,
            causal_refs=causal_refs,
            fork_origin=self.fork_origin if not self.events else None,
            side_effect_class=side_effect_class,
            schema_version=self.schema_version,
        )
        attach_obs(
            env,
            self._prev_obs,
            wall_clock_ns=_clock.wall_ns(),
            monotonic_ns=_clock.monotonic_ns(),
            duration_ns=duration_ns,
            info=info,
        )
        self._prev_obs = env["obs"]["obs_hash"]
        self._appender.append(env)
        self.events.append(env)
        return env

    def finalize(
        self,
        *,
        environment_fingerprint: Mapping[str, Any],
        effect_policy_digest: str,
        normalizers: Mapping[str, Any] | None = None,
        ancestors: Sequence[Mapping[str, Any]] = (),
        signing_key: SigningKey | None = None,
    ) -> dict[str, Any]:
        """fsync the event log and write the manifest (signed only when a key is given)."""
        self._appender.close()
        manifest = build_manifest(
            run_id=self.run_id,
            events=self.events,
            environment_fingerprint=environment_fingerprint,
            effect_policy_digest=effect_policy_digest,
            normalizers=normalizers,
            ancestors=ancestors,
        )
        if signing_key is not None:
            manifest = sign_manifest(manifest, signing_key)
        self.bundle.write_manifest(self.run_id, manifest)
        return manifest

    def close(self) -> None:
        self._appender.close()
