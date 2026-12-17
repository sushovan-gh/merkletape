"""Verifiable Replay Certificate and the deterministic divergence classifier (section 2.6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from merkletape.core import _clock
from merkletape.core.canonical import (
    CanonicalizationError,
    canonicalize,
    encode_int,
    escape_pointer,
    loads,
)
from merkletape.core.events import (
    CALL_EVENT_TYPES,
    NONDET_EVENT_TYPES,
    EventType,
    content_key,
)
from merkletape.core.hashing import (
    cert_digest,
    cert_signing_input,
    is_digest,
    manifest_digest,
    payload_digest,
)
from merkletape.core.signing import (
    HAVE_CRYPTO,
    SigningKey,
    b64u_decode,
    key_id_for,
    verify_signature,
)
from merkletape.core.store.bundle import Bundle, DirBundle, json_bytes
from merkletape.core.verify import InvalidReason, verify_run_full

CERT_VERSION = "merkletape-cert/0.1"
CERT_FIELDS = frozenset(
    {
        "cert_version",
        "subject",
        "replay",
        "verdict",
        "divergence",
        "guard",
        "issued_at_ns",
        "verifier_key_id",
        "verifier_public_key",
        "signature",
    }
)
DIVERGENCE_FIELDS = frozenset(
    {
        "first_divergent_seq",
        "expected_hash",
        "actual_hash",
        "expected_event_type",
        "actual_event_type",
        "field_diffs",
        "divergence_reason",
        "contributing",
        "matched_prefix_hash",
    }
)
MAX_FIELD_DIFFS = 64
_DIFF_IGNORED = frozenset({"event_hash", "payload_digest", "obs", "parent_event_hash", "event_id"})


class CertVerdict(StrEnum):
    MATCH = "MATCH"
    DIVERGED = "DIVERGED"


class ReplayMode(StrEnum):
    OFFLINE_REPLAY = "OFFLINE_REPLAY"
    HYBRID_FORK = "HYBRID_FORK"
    LIVE_SHADOW = "LIVE_SHADOW"


class DivergenceReason(StrEnum):
    """Typed divergence reasons, in the order in which the rules are evaluated."""

    TAMPERED_TRACE = "TAMPERED_TRACE"
    SCHEMA_VERSION_MISMATCH = "SCHEMA_VERSION_MISMATCH"
    SDK_DRIFT = "SDK_DRIFT"
    UNRECORDED_NONDETERMINISM = "UNRECORDED_NONDETERMINISM"
    ORDERING_DIVERGENCE = "ORDERING_DIVERGENCE"
    NON_DETERMINISTIC_TOOL_ARGS = "NON_DETERMINISTIC_TOOL_ARGS"
    NON_DETERMINISTIC_LLM_REQUEST = "NON_DETERMINISTIC_LLM_REQUEST"
    STALE_EXTERNAL_STATE = "STALE_EXTERNAL_STATE"
    UNRECORDED_SIDE_EFFECT = "UNRECORDED_SIDE_EFFECT"
    MISSING_EVENT = "MISSING_EVENT"
    UNKNOWN = "UNKNOWN"


REASON_VALUES = frozenset(r.value for r in DivergenceReason)


@dataclass(frozen=True)
class GuardDetection:
    """A direct clock/RNG/env read seen by BoundaryGuard before event at_seq was emitted."""

    at_seq: int
    source: str


@dataclass
class ClassifierContext:
    recorded_packages: Mapping[str, Any] = field(default_factory=dict)
    replay_packages: Mapping[str, Any] = field(default_factory=dict)
    detections: Sequence[GuardDetection] = ()


# field diffs ----------------------------------------------------------------------------------

_MISSING = object()


def _digest_or_none(value: Any) -> str | None:
    if value is _MISSING:
        return None
    try:
        return payload_digest(value)
    except CanonicalizationError:
        return None


def _utf16(key: str) -> bytes:
    return key.encode("utf-16-be", errors="surrogatepass")


def _walk(expected: Any, actual: Any, pointer: str, out: list[dict[str, Any]]) -> None:
    if len(out) >= MAX_FIELD_DIFFS:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual), key=_utf16):
            _walk(
                expected.get(key, _MISSING),
                actual.get(key, _MISSING),
                f"{pointer}/{escape_pointer(key)}",
                out,
            )
        return
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _walk(e, a, f"{pointer}/{i}", out)
        return
    if type(expected) is not type(actual) or expected != actual:
        out.append(
            {
                "pointer": pointer or "/",
                "expected_digest": _digest_or_none(expected),
                "actual_digest": _digest_or_none(actual),
            }
        )


def field_diffs(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[dict[str, Any]]:
    """JSON-pointer diffs between two envelopes (links, hashes and observations excluded)."""
    out: list[dict[str, Any]] = []
    e = {k: v for k, v in expected.items() if k not in _DIFF_IGNORED}
    a = {k: v for k, v in actual.items() if k not in _DIFF_IGNORED}
    _walk(e, a, "", out)
    return out


# classifier -----------------------------------------------------------------------------------


def _under(diffs: Sequence[Mapping[str, Any]], *prefixes: str) -> bool:
    return bool(diffs) and all(
        any(d["pointer"] == p or d["pointer"].startswith(p + "/") for p in prefixes) for d in diffs
    )


def _is_structural(diffs: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        d["expected_digest"] is None
        or d["actual_digest"] is None
        or d["pointer"].endswith("schema_digest")
        or d["pointer"].endswith("request_options_digest")
        for d in diffs
    )


_SCHEMA_SEGMENTS = frozenset({"inputSchema", "outputSchema", "params_json_schema", "args_schema"})


def _location_class(e: Mapping[str, Any], a: Mapping[str, Any], diffs: Sequence[Any]) -> str | None:
    if e["event_type"] != a["event_type"]:
        return None
    if a["event_type"] == EventType.TOOL_CALL.value and _under(diffs, "/payload/args"):
        return DivergenceReason.NON_DETERMINISTIC_TOOL_ARGS.value
    if a["event_type"] == EventType.LLM_REQUEST.value and _under(
        diffs, "/payload/messages", "/payload/params"
    ):
        return DivergenceReason.NON_DETERMINISTIC_LLM_REQUEST.value
    return None


def make_divergence(
    *,
    seq: int,
    reason: DivergenceReason,
    expected: Mapping[str, Any] | None,
    actual: Mapping[str, Any] | None,
    matched_prefix_hash: str | None,
    diffs: Sequence[Mapping[str, Any]] = (),
    contributing: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "first_divergent_seq": seq,
        "expected_hash": expected["event_hash"] if expected else None,
        "actual_hash": actual["event_hash"] if actual else None,
        "expected_event_type": expected["event_type"] if expected else None,
        "actual_event_type": actual["event_type"] if actual else None,
        "field_diffs": [dict(d) for d in diffs],
        "divergence_reason": reason.value,
        "contributing": sorted(set(contributing)),
        "matched_prefix_hash": matched_prefix_hash,
    }


def classify(
    recorded: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
    ctx: ClassifierContext | None = None,
) -> dict[str, Any] | None:
    """Return None for an exact match, else the divergence object with a typed reason.

    Rules TAMPERED_TRACE and SCHEMA_VERSION_MISMATCH are decided before replay starts (see
    pre_replay_divergence); the remaining rules are evaluated here, in the specified order.
    """
    ctx = ctx or ClassifierContext()
    base = recorded[0]["seq"] if recorded else 0
    i = 0
    while i < len(recorded) and i < len(actual) and (
        recorded[i]["event_hash"] == actual[i]["event_hash"]
    ):
        i += 1
    if i == len(recorded) == len(actual):
        return None
    seq = base + i
    prefix = recorded[i - 1]["event_hash"] if i > 0 else None
    e = recorded[i] if i < len(recorded) else None
    a = actual[i] if i < len(actual) else None
    guard_hit = any(d.at_seq <= seq for d in ctx.detections)

    def result(
        reason: DivergenceReason, diffs: Sequence[Any] = (), contributing: Sequence[str] = ()
    ) -> dict[str, Any]:
        return make_divergence(
            seq=seq,
            reason=reason,
            expected=e,
            actual=a,
            matched_prefix_hash=prefix,
            diffs=diffs,
            contributing=contributing,
        )

    if a is None:
        return result(DivergenceReason.MISSING_EVENT)
    if e is None:
        if guard_hit or a["event_type"] in NONDET_EVENT_TYPES:
            return result(DivergenceReason.UNRECORDED_NONDETERMINISM)
        return result(DivergenceReason.UNRECORDED_SIDE_EFFECT)

    diffs = field_diffs(e, a)
    location = _location_class(e, a, diffs)
    same_type = e["event_type"] == a["event_type"]

    # SDK_DRIFT: structural change in a request; tool/tools schema digests count on their own.
    if same_type and a["event_type"] in CALL_EVENT_TYPES and diffs:
        same_target = a["actor"].get("name") == e["actor"].get("name")
        schema_diff = same_target and any(d["pointer"].endswith("schema_digest") for d in diffs)
        packages_differ = dict(ctx.recorded_packages) != dict(ctx.replay_packages)
        if schema_diff or (packages_differ and _is_structural(diffs)):
            return result(DivergenceReason.SDK_DRIFT, diffs)

    # SDK_DRIFT: a tool catalog result (for example MCP tools/list) whose schemas changed.
    if (
        same_type
        and a["event_type"] == EventType.TOOL_RESULT.value
        and a["actor"].get("name") == e["actor"].get("name")
        and diffs
        and all(_SCHEMA_SEGMENTS & set(d["pointer"].split("/")) for d in diffs)
    ):
        return result(DivergenceReason.SDK_DRIFT, diffs)

    if guard_hit or (a["event_type"] in NONDET_EVENT_TYPES and not same_type):
        return result(
            DivergenceReason.UNRECORDED_NONDETERMINISM, diffs, [location] if location else []
        )

    if same_type:
        a_key = content_key(a)
        for j in range(i + 1, len(recorded)):
            if recorded[j]["event_type"] != a["event_type"]:
                break
            if content_key(recorded[j]) == a_key:
                return result(DivergenceReason.ORDERING_DIVERGENCE, diffs)

    if location is not None:
        return result(DivergenceReason(location), diffs)

    same_actor = a["actor"].get("name") == e["actor"].get("name")
    if same_type and same_actor and any(
        d["pointer"].startswith(("/payload/state_before", "/payload/state_after"))
        or (e["event_type"] == EventType.STATE_SNAPSHOT.value and d["pointer"].startswith(
            ("/payload/digest", "/payload/check")
        ))
        for d in diffs
    ):
        return result(DivergenceReason.STALE_EXTERNAL_STATE, diffs)

    if a["event_type"] in CALL_EVENT_TYPES and (
        not same_type or a["actor"].get("name") != e["actor"].get("name")
    ):
        return result(DivergenceReason.UNRECORDED_SIDE_EFFECT, diffs)

    skipped = i + 1 < len(recorded) and content_key(recorded[i + 1]) == content_key(a)
    if (a["event_type"] == EventType.RUN_END.value and not same_type) or skipped:
        return result(DivergenceReason.MISSING_EVENT, diffs)

    return result(DivergenceReason.UNKNOWN, diffs)


def pre_replay_divergence(
    reason: DivergenceReason,
    seq: int | None,
    recorded: Sequence[Mapping[str, Any]],
    detail: str = "",
) -> dict[str, Any]:
    """Divergence for a recording that cannot be replayed (tampered or unsupported)."""
    base = recorded[0]["seq"] if recorded else 0
    s = seq if seq is not None else base
    idx = s - base
    expected = recorded[idx] if 0 <= idx < len(recorded) else None
    exp_hash = expected.get("event_hash") if expected else None
    return {
        "first_divergent_seq": s,
        "expected_hash": exp_hash if is_digest(exp_hash) else None,
        "actual_hash": None,
        "expected_event_type": expected.get("event_type") if expected else None,
        "actual_event_type": None,
        "field_diffs": [],
        "divergence_reason": reason.value,
        "contributing": [],
        "matched_prefix_hash": None,
    }


# certificate --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayCertificate:
    """A signed (or explicitly unsigned) statement about one replay of one recorded run."""

    data: dict[str, Any]

    @property
    def verdict(self) -> CertVerdict:
        return CertVerdict(self.data["verdict"])

    @property
    def divergence(self) -> dict[str, Any] | None:
        div: dict[str, Any] | None = self.data["divergence"]
        return div

    @property
    def signed(self) -> bool:
        return self.data["signature"] is not None

    @property
    def digest(self) -> str:
        return cert_digest(self.data)

    def to_bytes(self) -> bytes:
        return json_bytes(self.data)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p

    def store_in(self, bundle: DirBundle) -> Path:
        return bundle.write_bytes(f"certs/{self.digest[7:]}.json", self.to_bytes())

    @classmethod
    def load(cls, path: str | Path) -> ReplayCertificate:
        obj = loads(Path(path).read_bytes())
        if not isinstance(obj, dict):
            raise ValueError("certificate is not a JSON object")
        return cls(obj)

    @classmethod
    def issue(
        cls,
        *,
        manifest: Mapping[str, Any],
        recorded: Sequence[Mapping[str, Any]],
        actual: Sequence[Mapping[str, Any]],
        environment_fingerprint: Mapping[str, Any],
        mode: ReplayMode = ReplayMode.OFFLINE_REPLAY,
        ctx: ClassifierContext | None = None,
        pre_divergence: Mapping[str, Any] | None = None,
        guard: Mapping[str, int] | None = None,
        signing_key: SigningKey | None = None,
        issued_at_ns: int | None = None,
    ) -> ReplayCertificate:
        """Classify the replay and build the certificate.

        MATCH cannot be constructed unless every replayed event_hash equals the recorded one
        and the replay head equals the manifest root_hash.
        """
        if pre_divergence is not None:
            divergence: dict[str, Any] | None = dict(pre_divergence)
        else:
            divergence = classify(recorded, actual, ctx)
        if divergence is None:
            exact = len(recorded) == len(actual) and all(
                r["event_hash"] == a["event_hash"] for r, a in zip(recorded, actual, strict=True)
            )
            if not exact or not actual or actual[-1]["event_hash"] != manifest["root_hash"]:
                raise ValueError("MATCH requires every event hash and the head to match")
        detections = list(ctx.detections) if ctx else []
        cert: dict[str, Any] = {
            "cert_version": CERT_VERSION,
            "subject": {
                "run_id": manifest["run_id"],
                "root_hash": manifest["root_hash"],
                "manifest_digest": manifest_digest(manifest),
                "recorder_key_id": manifest["key_id"],
            },
            "replay": {
                "mode": ReplayMode(mode).value,
                "environment_fingerprint": dict(environment_fingerprint),
                "events_compared": len(actual),
                "replay_head_hash": actual[-1]["event_hash"] if actual else None,
            },
            "verdict": (CertVerdict.MATCH if divergence is None else CertVerdict.DIVERGED).value,
            "divergence": divergence,
            "guard": {
                "violations": 0,
                "stale_state_flags": 0,
                "unrecorded_reads": len(detections),
                **(guard or {}),
            },
            "issued_at_ns": encode_int(_clock.wall_ns() if issued_at_ns is None else issued_at_ns),
            "verifier_key_id": None,
            "verifier_public_key": None,
            "signature": None,
        }
        if signing_key is not None:
            cert["verifier_key_id"] = signing_key.key_id
            cert["verifier_public_key"] = signing_key.public_key_b64
            cert["signature"] = signing_key.sign(cert_signing_input(cert))
        return cls(cert)


# verify-cert --------------------------------------------------------------------------------


class CertProblem(StrEnum):
    MALFORMED_CERT = "MALFORMED_CERT"
    UNSUPPORTED_CERT_VERSION = "UNSUPPORTED_CERT_VERSION"
    SIGNATURE_MISSING = "SIGNATURE_MISSING"
    KEY_ID_MISMATCH = "KEY_ID_MISMATCH"
    SIGNATURE_INVALID = "SIGNATURE_INVALID"
    SIGNATURE_UNVERIFIABLE = "SIGNATURE_UNVERIFIABLE"
    UNTRUSTED_VERIFIER = "UNTRUSTED_VERIFIER"
    SUBJECT_NOT_FOUND = "SUBJECT_NOT_FOUND"
    SUBJECT_MISMATCH = "SUBJECT_MISMATCH"
    SUBJECT_INVALID = "SUBJECT_INVALID"
    INCONSISTENT_VERDICT = "INCONSISTENT_VERDICT"


@dataclass(frozen=True)
class CertCheck:
    ok: bool
    verdict: str | None
    signed: bool
    problem: CertProblem | None = None
    detail: str = ""

    def summary(self) -> str:
        sig = "signed" if self.signed else "unsigned"
        if self.ok:
            return f"CERT_VALID ({self.verdict}, {sig})"
        return f"CERT_INVALID({self.problem}){': ' + self.detail if self.detail else ''}"


def verify_certificate(
    cert: Mapping[str, Any],
    bundle: Bundle,
    *,
    expected_verifier_key_id: str | None = None,
) -> CertCheck:
    """Check a certificate's signature and that its claims are consistent with the bundle."""
    verdict = cert.get("verdict") if isinstance(cert, Mapping) else None

    def bad(problem: CertProblem, detail: str = "", signed: bool = False) -> CertCheck:
        return CertCheck(False, verdict if isinstance(verdict, str) else None, signed, problem,
                         detail)

    if set(cert) != CERT_FIELDS:
        return bad(CertProblem.MALFORMED_CERT, "fields differ from the schema")
    if cert["cert_version"] != CERT_VERSION:
        return bad(CertProblem.UNSUPPORTED_CERT_VERSION, str(cert["cert_version"]))
    if verdict not in (CertVerdict.MATCH.value, CertVerdict.DIVERGED.value):
        return bad(CertProblem.MALFORMED_CERT, "unknown verdict")

    signed = False
    if cert["signature"] is None:
        if cert["verifier_key_id"] is not None or cert["verifier_public_key"] is not None:
            return bad(CertProblem.SIGNATURE_MISSING)
    else:
        pub = cert["verifier_public_key"]
        try:
            raw = b64u_decode(pub) if isinstance(pub, str) else b""
        except ValueError:
            raw = b""
        if len(raw) != 32 or cert["verifier_key_id"] != key_id_for(raw):
            return bad(CertProblem.KEY_ID_MISMATCH)
        if not HAVE_CRYPTO:
            return bad(CertProblem.SIGNATURE_UNVERIFIABLE, "install merkletape[signing]")
        if not isinstance(cert["signature"], str) or not verify_signature(
            pub, cert_signing_input(cert), cert["signature"]
        ):
            return bad(CertProblem.SIGNATURE_INVALID)
        signed = True
    if expected_verifier_key_id is not None and (
        not signed or cert["verifier_key_id"] != expected_verifier_key_id
    ):
        return bad(CertProblem.UNTRUSTED_VERIFIER, str(cert["verifier_key_id"]), signed)

    subject = cert["subject"]
    if not isinstance(subject, Mapping) or not isinstance(subject.get("run_id"), str):
        return bad(CertProblem.MALFORMED_CERT, "bad subject", signed)
    run_id = subject["run_id"]
    try:
        manifest = bundle.manifest(run_id)
    except Exception as exc:  # malformed manifest file
        return bad(CertProblem.SUBJECT_INVALID, str(exc), signed)
    if manifest is None:
        return bad(CertProblem.SUBJECT_NOT_FOUND, run_id, signed)
    try:
        mdigest = manifest_digest(manifest)
    except CanonicalizationError as exc:
        return bad(CertProblem.SUBJECT_INVALID, str(exc), signed)
    if (
        subject.get("manifest_digest") != mdigest
        or subject.get("root_hash") != manifest.get("root_hash")
        or subject.get("recorder_key_id") != manifest.get("key_id")
    ):
        return bad(CertProblem.SUBJECT_MISMATCH, "subject does not match the bundle", signed)

    vr = verify_run_full(bundle, run_id)
    div = cert["divergence"]
    replay = cert["replay"]
    if not isinstance(replay, Mapping):
        return bad(CertProblem.MALFORMED_CERT, "bad replay section", signed)
    compared = replay.get("events_compared")

    if verdict == CertVerdict.MATCH.value:
        if not vr.result.ok:
            return bad(CertProblem.SUBJECT_INVALID, vr.result.summary(), signed)
        if (
            div is not None
            or compared != manifest["head_seq"] + 1  # lineage length (== event_count for roots)
            or replay.get("replay_head_hash") != manifest["root_hash"]
        ):
            return bad(CertProblem.INCONSISTENT_VERDICT, "MATCH claims do not hold", signed)
        return CertCheck(True, verdict, signed)

    if not isinstance(div, Mapping) or set(div) != DIVERGENCE_FIELDS:
        return bad(CertProblem.MALFORMED_CERT, "bad divergence object", signed)
    reason = div["divergence_reason"]
    if reason not in REASON_VALUES or not all(c in REASON_VALUES for c in div["contributing"]):
        return bad(CertProblem.MALFORMED_CERT, "unknown divergence reason", signed)
    if reason in (DivergenceReason.TAMPERED_TRACE.value,
                  DivergenceReason.SCHEMA_VERSION_MISMATCH.value):
        # The claim is only true if the recording really fails verification.
        unsupported = vr.result.reason is InvalidReason.UNSUPPORTED_SCHEMA_VERSION
        if vr.result.ok and reason == DivergenceReason.TAMPERED_TRACE.value:
            return bad(CertProblem.INCONSISTENT_VERDICT, "recording verifies cleanly", signed)
        if reason == DivergenceReason.TAMPERED_TRACE.value and unsupported:
            return bad(CertProblem.INCONSISTENT_VERDICT, "schema issue, not tampering", signed)
        return CertCheck(True, verdict, signed)
    if not vr.result.ok:
        return bad(CertProblem.SUBJECT_INVALID, vr.result.summary(), signed)
    events = vr.events
    if events and events[0]["fork_origin"] is not None:
        from merkletape.core.verify import LineageError, lineage_events

        try:
            events = lineage_events(bundle, run_id)
        except LineageError as exc:
            return bad(CertProblem.SUBJECT_INVALID, str(exc), signed)
    seq = div["first_divergent_seq"]
    base = events[0]["seq"]
    if type(seq) is not int or not 0 <= seq - base <= len(events):
        return bad(CertProblem.INCONSISTENT_VERDICT, "first_divergent_seq out of range", signed)
    idx = seq - base
    expected = events[idx] if idx < len(events) else None
    prefix = events[idx - 1]["event_hash"] if idx > 0 else None
    if (
        div["expected_hash"] != (expected["event_hash"] if expected else None)
        or div["expected_event_type"] != (expected["event_type"] if expected else None)
        or div["matched_prefix_hash"] != prefix
        or (div["actual_hash"] is not None and div["actual_hash"] == div["expected_hash"])
        or type(compared) is not int
        or compared > idx + 1
    ):
        return bad(CertProblem.INCONSISTENT_VERDICT, "divergence does not match the bundle", signed)
    try:
        canonicalize(dict(cert), allow_floats=False)
    except CanonicalizationError as exc:
        return bad(CertProblem.MALFORMED_CERT, str(exc), signed)
    return CertCheck(True, verdict, signed)
