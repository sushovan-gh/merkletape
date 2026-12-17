"""Full chain, manifest, signature and ancestry verification (merkletape verify).

Verdicts follow docs/architecture.md section 2.5: VALID_SIGNED, VALID_UNSIGNED, or
INVALID(reason, seq). A run is only ever reported as signed after its Ed25519 signature has
actually been checked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from merkletape.core.canonical import CanonicalizationError, canonicalize, is_int_value, loads
from merkletape.core.events import (
    COMPONENT_VALUES,
    EFFECT_VALUES,
    ENVELOPE_FIELDS,
    FORK_ORIGIN_FIELDS,
    OBS_FIELDS,
    OBS_OPTIONAL_FIELDS,
    SUPPORTED_SCHEMA_VERSIONS,
    TOOL_EVENT_TYPES,
    EventType,
    is_redacted,
)
from merkletape.core.hashing import (
    ZERO_DIGEST,
    DigestFormatError,
    event_hash,
    is_digest,
    manifest_digest,
    manifest_signing_input,
    obs_hash,
    payload_digest,
)
from merkletape.core.manifest import CANONICALIZATION, HASH_ALG, MANIFEST_FIELDS
from merkletape.core.signing import (
    HAVE_CRYPTO,
    b64u_decode,
    key_id_for,
    verify_signature,
)
from merkletape.core.store.bundle import Bundle, BundleError
from merkletape.core.store.jsonl import split_lines

EVENT_TYPE_VALUES = frozenset(e.value for e in EventType)
MAX_ANCESTRY_DEPTH = 64


class Verdict(StrEnum):
    VALID_SIGNED = "VALID_SIGNED"
    VALID_UNSIGNED = "VALID_UNSIGNED"
    INVALID = "INVALID"


class InvalidReason(StrEnum):
    MISSING_RUN = "MISSING_RUN"
    EMPTY_RUN = "EMPTY_RUN"
    TORN_LINE = "TORN_LINE"
    MALFORMED_EVENT = "MALFORMED_EVENT"
    NON_CANONICAL_ENCODING = "NON_CANONICAL_ENCODING"
    UNSUPPORTED_SCHEMA_VERSION = "UNSUPPORTED_SCHEMA_VERSION"
    SEQ_GAP = "SEQ_GAP"
    RUN_ID_MISMATCH = "RUN_ID_MISMATCH"
    EVENT_ID_MISMATCH = "EVENT_ID_MISMATCH"
    FIRST_EVENT_NOT_RUN_START = "FIRST_EVENT_NOT_RUN_START"
    FORK_ORIGIN_INVALID = "FORK_ORIGIN_INVALID"
    PARENT_LINK_BROKEN = "PARENT_LINK_BROKEN"
    PAYLOAD_DIGEST_MISMATCH = "PAYLOAD_DIGEST_MISMATCH"
    HEADER_NOT_CANONICAL = "HEADER_NOT_CANONICAL"
    EVENT_HASH_MISMATCH = "EVENT_HASH_MISMATCH"
    OBS_HASH_MISMATCH = "OBS_HASH_MISMATCH"
    MISSING_MANIFEST = "MISSING_MANIFEST"
    MALFORMED_MANIFEST = "MALFORMED_MANIFEST"
    MANIFEST_MISMATCH = "MANIFEST_MISMATCH"
    SIGNATURE_MISSING = "SIGNATURE_MISSING"
    KEY_ID_MISMATCH = "KEY_ID_MISMATCH"
    SIGNATURE_INVALID = "SIGNATURE_INVALID"
    SIGNATURE_UNVERIFIABLE = "SIGNATURE_UNVERIFIABLE"
    SIGNATURE_REQUIRED = "SIGNATURE_REQUIRED"
    UNTRUSTED_KEY = "UNTRUSTED_KEY"
    ANCESTOR_INVALID = "ANCESTOR_INVALID"
    ANCESTRY_MISMATCH = "ANCESTRY_MISMATCH"


@dataclass(frozen=True)
class VerifyResult:
    verdict: Verdict
    run_id: str
    reason: InvalidReason | None = None
    seq: int | None = None
    detail: str = ""
    key_id: str | None = None
    event_count: int = 0
    root_hash: str | None = None
    redacted_events: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict is not Verdict.INVALID

    @property
    def signed(self) -> bool:
        return self.verdict is Verdict.VALID_SIGNED

    def summary(self) -> str:
        if self.ok:
            return self.verdict.value
        loc = f", seq={self.seq}" if self.seq is not None else ""
        return f"INVALID({self.reason}{loc})"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        d["reason"] = self.reason.value if self.reason else None
        d["summary"] = self.summary()
        return d


@dataclass
class _ChainError(Exception):
    reason: InvalidReason
    seq: int | None
    detail: str = ""


@dataclass
class ChainCheck:
    events: list[dict[str, Any]] = field(default_factory=list)
    error: _ChainError | None = None
    redacted: int = 0


def _fail(reason: InvalidReason, seq: int | None, detail: str = "") -> _ChainError:
    return _ChainError(reason, seq, detail)


def _check_shape(env: Any, seq: int) -> None:
    if not isinstance(env, dict) or set(env) != ENVELOPE_FIELDS:
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, "envelope fields do not match the schema")
    if env["event_type"] not in EVENT_TYPE_VALUES:
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, f"unknown event_type {env['event_type']!r}")
    actor = env["actor"]
    if (
        not isinstance(actor, dict)
        or set(actor) != {"component", "name", "call_id"}
        or actor["component"] not in COMPONENT_VALUES
        or not isinstance(actor["name"], str)
        or not (actor["call_id"] is None or isinstance(actor["call_id"], str))
    ):
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, "malformed actor")
    sec = env["side_effect_class"]
    if env["event_type"] in TOOL_EVENT_TYPES:
        if sec not in EFFECT_VALUES:
            raise _fail(InvalidReason.MALFORMED_EVENT, seq, "tool event needs side_effect_class")
    elif sec is not None:
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, "side_effect_class must be null")
    refs = env["causal_refs"]
    if not isinstance(refs, list) or not all(is_digest(r) for r in refs) or refs != sorted(refs):
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, "causal_refs must be a sorted digest list")
    for key in ("parent_event_hash", "payload_digest", "event_hash"):
        if not is_digest(env[key]):
            raise _fail(InvalidReason.MALFORMED_EVENT, seq, f"{key} is not a sha256 digest")
    obs = env["obs"]
    if (
        not isinstance(obs, dict)
        or set(obs) - OBS_OPTIONAL_FIELDS != OBS_FIELDS
        or not isinstance(obs.get("info", {}), dict)
        or not all(is_int_value(obs[k]) for k in OBS_FIELDS - {"obs_hash"})
        or not is_digest(obs["obs_hash"])
    ):
        raise _fail(InvalidReason.MALFORMED_EVENT, seq, "malformed obs")


def check_event_lines(data: bytes, run_id: str) -> ChainCheck:
    """Re-canonicalize and re-hash every event; check seq continuity and every link."""
    result = ChainCheck()
    split = split_lines(data)
    prev_hash = ZERO_DIGEST
    prev_obs = ZERO_DIGEST
    first_seq = 0
    try:
        for idx, line in enumerate(split.lines):
            expected_seq = first_seq + idx
            try:
                env = loads(line)
            except CanonicalizationError as exc:
                raise _fail(InvalidReason.MALFORMED_EVENT, expected_seq, str(exc)) from exc
            _check_shape(env, expected_seq)
            if idx == 0:
                if env["event_type"] != EventType.RUN_START.value:
                    raise _fail(InvalidReason.FIRST_EVENT_NOT_RUN_START, expected_seq)
                fo = env["fork_origin"]
                if fo is None:
                    first_seq, prev_hash = 0, ZERO_DIGEST
                else:
                    if (
                        not isinstance(fo, dict)
                        or set(fo) != FORK_ORIGIN_FIELDS
                        or type(fo["source_seq"]) is not int
                        or not is_digest(fo["source_event_hash"])
                    ):
                        raise _fail(InvalidReason.FORK_ORIGIN_INVALID, env["seq"], "bad fields")
                    first_seq = fo["source_seq"] + 1
                    prev_hash = fo["source_event_hash"]
                expected_seq = first_seq
            elif env["fork_origin"] is not None:
                raise _fail(
                    InvalidReason.FORK_ORIGIN_INVALID, expected_seq, "fork_origin after RUN_START"
                )
            try:
                if canonicalize(env) != line:
                    raise _fail(InvalidReason.NON_CANONICAL_ENCODING, expected_seq)
            except CanonicalizationError as exc:
                raise _fail(InvalidReason.MALFORMED_EVENT, expected_seq, str(exc)) from exc
            if env["schema_version"] not in SUPPORTED_SCHEMA_VERSIONS:
                raise _fail(
                    InvalidReason.UNSUPPORTED_SCHEMA_VERSION, expected_seq, env["schema_version"]
                )
            if env["seq"] != expected_seq:
                raise _fail(InvalidReason.SEQ_GAP, expected_seq, f"found seq {env['seq']!r}")
            if env["run_id"] != run_id:
                raise _fail(InvalidReason.RUN_ID_MISMATCH, expected_seq, env["run_id"])
            if env["event_id"] != f"{run_id}/{expected_seq}":
                raise _fail(InvalidReason.EVENT_ID_MISMATCH, expected_seq, env["event_id"])
            if env["parent_event_hash"] != prev_hash:
                raise _fail(InvalidReason.PARENT_LINK_BROKEN, expected_seq)
            if is_redacted(env["payload"]):
                result.redacted += 1
            elif payload_digest(env["payload"]) != env["payload_digest"]:
                raise _fail(InvalidReason.PAYLOAD_DIGEST_MISMATCH, expected_seq)
            try:
                recomputed = event_hash(env)
            except CanonicalizationError as exc:
                raise _fail(InvalidReason.HEADER_NOT_CANONICAL, expected_seq, str(exc)) from exc
            except DigestFormatError as exc:
                raise _fail(InvalidReason.MALFORMED_EVENT, expected_seq, str(exc)) from exc
            if recomputed != env["event_hash"]:
                raise _fail(InvalidReason.EVENT_HASH_MISMATCH, expected_seq)
            if obs_hash(env["event_hash"], env["obs"], prev_obs) != env["obs"]["obs_hash"]:
                raise _fail(InvalidReason.OBS_HASH_MISMATCH, expected_seq)
            prev_hash = env["event_hash"]
            prev_obs = env["obs"]["obs_hash"]
            result.events.append(env)
        if split.torn is not None:
            raise _fail(
                InvalidReason.TORN_LINE,
                first_seq + len(split.lines),
                "final line has no newline terminator (torn write)",
            )
    except _ChainError as err:
        result.error = err
    return result


def load_events(bundle: Bundle, run_id: str) -> list[dict[str, Any]]:
    """Best-effort parse of a run's events without any verification (for inspect)."""
    out = []
    for line in split_lines(bundle.events_bytes(run_id) or b"").lines:
        try:
            env = loads(line)
        except CanonicalizationError:
            break
        if isinstance(env, dict):
            out.append(env)
    return out


@dataclass(frozen=True)
class VerifiedRun:
    result: VerifyResult
    events: list[dict[str, Any]]
    manifest: dict[str, Any] | None


def _invalid(run_id: str, reason: InvalidReason, seq: int | None, detail: str = "") -> VerifyResult:
    return VerifyResult(Verdict.INVALID, run_id, reason, seq, detail)


def verify_run_full(
    bundle: Bundle,
    run_id: str,
    *,
    require_signed: bool = False,
    expected_key_id: str | None = None,
    _stack: tuple[str, ...] = (),
) -> VerifiedRun:
    """Verify one run and return its parsed events and manifest alongside the verdict."""
    data = bundle.events_bytes(run_id)
    if data is None:
        return VerifiedRun(_invalid(run_id, InvalidReason.MISSING_RUN, None), [], None)
    chk = check_event_lines(data, run_id)
    if chk.error is not None:
        err = chk.error
        return VerifiedRun(_invalid(run_id, err.reason, err.seq, err.detail), chk.events, None)
    events = chk.events
    if not events:
        return VerifiedRun(_invalid(run_id, InvalidReason.EMPTY_RUN, 0), events, None)
    try:
        manifest = bundle.manifest(run_id)
    except (CanonicalizationError, BundleError) as exc:
        return VerifiedRun(
            _invalid(run_id, InvalidReason.MALFORMED_MANIFEST, None, str(exc)), events, None
        )
    if manifest is None:
        return VerifiedRun(_invalid(run_id, InvalidReason.MISSING_MANIFEST, None), events, None)
    if set(manifest) != MANIFEST_FIELDS:
        return VerifiedRun(
            _invalid(run_id, InvalidReason.MALFORMED_MANIFEST, None, "manifest fields differ"),
            events,
            manifest,
        )

    def done(res: VerifyResult) -> VerifiedRun:
        return VerifiedRun(res, events, manifest)

    first, last = events[0], events[-1]
    n = len(events)
    expected: dict[str, Any] = {
        "schema_version": first["schema_version"],
        "run_id": run_id,
        "fork_origin": first["fork_origin"],
        "event_count": n,
        "head_seq": last["seq"],
        "root_hash": last["event_hash"],
        "obs_root_hash": last["obs"]["obs_hash"],
        "first_event_hash": first["event_hash"],
        "canonicalization": CANONICALIZATION,
        "hash_alg": HASH_ALG,
    }
    for name, value in expected.items():
        if manifest[name] != value:
            claimed = manifest.get("event_count")
            count = min(n, claimed) if type(claimed) is int else n
            seq = first["seq"] + count if name in ("event_count", "head_seq") else last["seq"]
            if name == "root_hash" and type(claimed) is int and claimed != n:
                seq = first["seq"] + min(n, claimed)
            return done(_invalid(run_id, InvalidReason.MANIFEST_MISMATCH, seq, name))

    # Signature: never treat an unchecked signature as valid.
    signed = False
    key_id = manifest["key_id"]
    if manifest["signature"] is None:
        if key_id is not None or manifest["public_key"] is not None:
            return done(_invalid(run_id, InvalidReason.SIGNATURE_MISSING, None))
    else:
        pub = manifest["public_key"]
        try:
            pub_raw = b64u_decode(pub) if isinstance(pub, str) else b""
        except ValueError:
            pub_raw = b""
        if len(pub_raw) != 32 or key_id != key_id_for(pub_raw):
            return done(_invalid(run_id, InvalidReason.KEY_ID_MISMATCH, None))
        if not HAVE_CRYPTO:
            return done(
                _invalid(
                    run_id,
                    InvalidReason.SIGNATURE_UNVERIFIABLE,
                    None,
                    "install merkletape[signing] to check Ed25519 signatures",
                )
            )
        sig = manifest["signature"]
        if not isinstance(sig, str) or not verify_signature(
            pub, manifest_signing_input(manifest), sig
        ):
            return done(_invalid(run_id, InvalidReason.SIGNATURE_INVALID, None))
        signed = True
    if expected_key_id is not None and (not signed or key_id != expected_key_id):
        return done(_invalid(run_id, InvalidReason.UNTRUSTED_KEY, None, f"key_id={key_id}"))
    if require_signed and not signed:
        return done(_invalid(run_id, InvalidReason.SIGNATURE_REQUIRED, None))

    # Ancestry (fork lineage is committed in the first event's hashed header).
    fo = first["fork_origin"]
    if fo is None:
        if manifest["ancestors"] != []:
            return done(_invalid(run_id, InvalidReason.ANCESTRY_MISMATCH, None))
    else:
        src_id = fo["source_run_id"]
        if src_id in _stack or len(_stack) >= MAX_ANCESTRY_DEPTH or src_id == run_id:
            return done(_invalid(run_id, InvalidReason.ANCESTRY_MISMATCH, first["seq"], "cycle"))
        src = verify_run_full(
            bundle,
            src_id,
            require_signed=require_signed,
            expected_key_id=expected_key_id,
            _stack=(*_stack, run_id),
        )
        if not src.result.ok or src.manifest is None:
            return done(
                _invalid(run_id, InvalidReason.ANCESTOR_INVALID, first["seq"], src.result.summary())
            )
        idx = fo["source_seq"] - src.events[0]["seq"]
        if not (
            0 <= idx < len(src.events)
            and src.events[idx]["event_hash"] == fo["source_event_hash"]
        ):
            return done(_invalid(run_id, InvalidReason.FORK_ORIGIN_INVALID, first["seq"]))
        expected_ancestors = [
            {
                "run_id": src_id,
                "root_hash": src.manifest["root_hash"],
                "manifest_digest": manifest_digest(src.manifest),
            },
            *src.manifest["ancestors"],
        ]
        if manifest["ancestors"] != expected_ancestors:
            return done(_invalid(run_id, InvalidReason.ANCESTRY_MISMATCH, None))

    return done(
        VerifyResult(
            Verdict.VALID_SIGNED if signed else Verdict.VALID_UNSIGNED,
            run_id,
            key_id=key_id if signed else None,
            event_count=n,
            root_hash=last["event_hash"],
            redacted_events=chk.redacted,
        )
    )


def verify_run(
    bundle: Bundle,
    run_id: str | None = None,
    *,
    require_signed: bool = False,
    expected_key_id: str | None = None,
) -> VerifyResult:
    if run_id is None:
        ids = bundle.run_ids()
        if len(ids) != 1:
            raise BundleError(f"bundle has {len(ids)} runs; pass run_id explicitly")
        run_id = ids[0]
    return verify_run_full(
        bundle, run_id, require_signed=require_signed, expected_key_id=expected_key_id
    ).result


class LineageError(ValueError):
    """A run's lineage cannot be materialized because it (or an ancestor) fails verification."""


def lineage_events(
    bundle: Bundle,
    run_id: str,
    *,
    require_signed: bool = False,
    expected_key_id: str | None = None,
) -> list[dict[str, Any]]:
    """The full verified event sequence of a run: every ancestor prefix, then its own events.

    For a root run this is its event list. For a fork it is the source's lineage up to and
    including fork_origin.source_seq, followed by the fork's own events (seqs are contiguous).
    """
    verified = verify_run_full(
        bundle, run_id, require_signed=require_signed, expected_key_id=expected_key_id
    )
    if not verified.result.ok:
        raise LineageError(verified.result.summary())
    return _materialize(bundle, verified.events, 0)


def _materialize(bundle: Bundle, events: list[dict[str, Any]], depth: int) -> list[dict[str, Any]]:
    fo = events[0]["fork_origin"]
    if fo is None:
        return list(events)
    if depth >= MAX_ANCESTRY_DEPTH:
        raise LineageError("ancestry too deep")
    src = load_events(bundle, fo["source_run_id"])
    prefix = _materialize(bundle, src, depth + 1)
    cut = fo["source_seq"] - prefix[0]["seq"]
    if not 0 <= cut < len(prefix) or prefix[cut]["event_hash"] != fo["source_event_hash"]:
        raise LineageError(f"fork origin of {events[0]['run_id']} is not in its source lineage")
    return prefix[: cut + 1] + list(events)


def verify_bundle(
    bundle: Bundle, *, require_signed: bool = False, expected_key_id: str | None = None
) -> list[VerifyResult]:
    return [
        verify_run(bundle, rid, require_signed=require_signed, expected_key_id=expected_key_id)
        for rid in bundle.run_ids()
    ]
