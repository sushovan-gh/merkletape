"""The fault library (docs/architecture.md 4.2).

Every fault is a pure function of (recorded TOOL_RESULT payload, params, seeded RNG, context):
the same seed always yields the same faulted payload. All parameters are integers or strings
(probabilities and fractions in parts per million), so plans hash without floats.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

FAULT_TYPES = (
    "LATENCY_SPIKE",
    "TIMEOUT",
    "PARTIAL_FAILURE",
    "MALFORMED_PAYLOAD",
    "STALE_DATA",
    "RATE_LIMIT",
    "SILENT_CORRUPTION",
)

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "LATENCY_SPIKE": {"delay_ms": 5000, "jitter_ms": 0, "clock": "virtual"},
    "TIMEOUT": {"after_ms": 30000, "error": "TimeoutError"},
    "PARTIAL_FAILURE": {"mode": "http_5xx", "keep_ppm": 500000, "status": 503},
    "MALFORMED_PAYLOAD": {"mode": "drop_required"},
    "STALE_DATA": {"from": "previous_snapshot"},
    "RATE_LIMIT": {"retry_after_s": 1, "burst": 1},
    "SILENT_CORRUPTION": {"mode": "numeric_perturb", "magnitude_ppm": 100000},
}

_MODES = {
    "PARTIAL_FAILURE": ("truncate", "http_5xx", "partial_list"),
    "MALFORMED_PAYLOAD": ("invalid_json", "drop_required", "type_flip", "extra_field"),
    "SILENT_CORRUPTION": ("numeric_perturb", "entity_swap", "off_by_one"),
}


class FaultNotApplicable(ValueError):
    """The fault cannot be applied to this tool result (for example no numeric field)."""


@dataclass(frozen=True)
class FaultSpec:
    fault_type: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.fault_type not in FAULT_TYPES:
            raise ValueError(f"unknown fault type {self.fault_type!r}; one of {FAULT_TYPES}")
        merged = {**DEFAULT_PARAMS[self.fault_type], **dict(self.params)}
        for key, value in merged.items():
            if isinstance(value, float) or not isinstance(value, (int, str)):
                raise ValueError(f"{self.fault_type}.{key} must be an int or str, got {value!r}")
        if self.fault_type in _MODES and merged["mode"] not in _MODES[self.fault_type]:
            raise ValueError(f"{self.fault_type}.mode must be one of {_MODES[self.fault_type]}")
        object.__setattr__(self, "params", merged)

    def to_json(self) -> dict[str, Any]:
        return {"fault_type": self.fault_type, "params": dict(self.params)}


@dataclass(frozen=True)
class FaultContext:
    tool: str
    #: Earlier recorded result payloads of the same tool or probed state scope (oldest first).
    history: Sequence[Mapping[str, Any]] = ()


@dataclass(frozen=True)
class FaultOutcome:
    payload: dict[str, Any]
    delay_ns: int = 0
    #: Further consecutive identical calls that also fail (RATE_LIMIT burst).
    extra_failures: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


# helpers ----------------------------------------------------------------------------------------


def _leaves(value: Any, pointer: str = "") -> list[tuple[str, Any]]:
    """(pointer, value) for every scalar leaf, in deterministic order."""
    if isinstance(value, dict):
        out: list[tuple[str, Any]] = []
        for k in sorted(value):
            esc = str(k).replace("~", "~0").replace("/", "~1")
            out += _leaves(value[k], f"{pointer}/{esc}")
        return out
    if isinstance(value, list):
        out = []
        for i, v in enumerate(value):
            out += _leaves(v, f"{pointer}/{i}")
        return out
    return [(pointer, value)]


def _lists(value: Any, pointer: str = "") -> list[tuple[str, list[Any]]]:
    out: list[tuple[str, list[Any]]] = []
    if isinstance(value, list):
        out.append((pointer, value))
        for i, v in enumerate(value):
            out += _lists(v, f"{pointer}/{i}")
    elif isinstance(value, dict):
        for k in sorted(value):
            esc = str(k).replace("~", "~0").replace("/", "~1")
            out += _lists(value[k], f"{pointer}/{esc}")
    return out


def _parts(pointer: str) -> list[str]:
    return [p.replace("~1", "/").replace("~0", "~") for p in pointer.split("/")[1:]]


def _get(doc: Any, pointer: str) -> Any:
    for part in _parts(pointer):
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def _set(doc: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parts = _parts(pointer)
    cur = doc
    for part in parts[:-1]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value
    return doc


def _delete(doc: Any, pointer: str) -> None:
    parts = _parts(pointer)
    cur = doc
    for part in parts[:-1]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    if isinstance(cur, list):
        del cur[int(parts[-1])]
    else:
        del cur[parts[-1]]


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _keep(n: int, keep_ppm: int) -> int:
    return max(0, min(n - 1, n * keep_ppm // 1_000_000)) if n else 0


def _error(err_type: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error": {"type": err_type, "message": message, **extra}}


def _ok_result(recorded: Mapping[str, Any]) -> Any:
    if recorded.get("status") != "ok":
        raise FaultNotApplicable("the recorded tool call did not succeed")
    return copy.deepcopy(recorded.get("result"))


def _with_result(recorded: Mapping[str, Any], result: Any) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in recorded.items() if k != "result"}
    out["result"] = result
    return out


# the faults --------------------------------------------------------------------------------------


def _latency(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
             ctx: FaultContext) -> FaultOutcome:
    delay_ms = int(p["delay_ms"]) + (rng.randint(0, int(p["jitter_ms"])) if p["jitter_ms"] else 0)
    return FaultOutcome(copy.deepcopy(dict(rec)), delay_ns=delay_ms * 1_000_000,
                        detail={"delay_ms": delay_ms, "clock": p["clock"]})


def _timeout(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
             ctx: FaultContext) -> FaultOutcome:
    after = int(p["after_ms"])
    if p["error"] == "http_504":
        payload = _error("HTTPError", f"HTTP 504 Gateway Timeout after {after} ms",
                         http_status=504)
    else:
        payload = _error("TimeoutError", f"{ctx.tool} timed out after {after} ms")
    return FaultOutcome(payload, delay_ns=after * 1_000_000, detail={"after_ms": after})


def _partial(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
             ctx: FaultContext) -> FaultOutcome:
    mode, keep = p["mode"], int(p["keep_ppm"])
    if mode == "http_5xx":
        status = int(p["status"])
        return FaultOutcome(_error("HTTPError", f"HTTP {status}", http_status=status),
                            detail={"mode": mode, "status": status})
    result = _ok_result(rec)
    if mode == "partial_list":
        lists = [(ptr, lst) for ptr, lst in _lists(result) if lst]
        if not lists:
            raise FaultNotApplicable("partial_list needs a non-empty list in the result")
        ptr, lst = lists[rng.randrange(len(lists))]
        kept = lst[: _keep(len(lst), keep)]
        return FaultOutcome(_with_result(rec, _set(result, ptr, kept)),
                            detail={"mode": mode, "pointer": ptr, "kept": len(kept),
                                    "of": len(lst)})
    # truncate
    if isinstance(result, str) and result:
        n = _keep(len(result), keep)
        return FaultOutcome(_with_result(rec, result[:n]), detail={"mode": mode, "kept": n})
    if isinstance(result, list) and result:
        n = _keep(len(result), keep)
        return FaultOutcome(_with_result(rec, result[:n]), detail={"mode": mode, "kept": n})
    if isinstance(result, dict) and result:
        keys = sorted(result)
        n = _keep(len(keys), keep)
        return FaultOutcome(_with_result(rec, {k: result[k] for k in keys[:n]}),
                            detail={"mode": mode, "kept_keys": keys[:n]})
    raise FaultNotApplicable("truncate needs a non-empty string, list or object result")


def _flip(v: Any) -> Any:
    if isinstance(v, bool):
        return "true" if v else "false"
    if _is_number(v):
        return str(v)
    if isinstance(v, str):
        return len(v)
    if v is None:
        return 0
    return str(v)


def _malformed(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
               ctx: FaultContext) -> FaultOutcome:
    mode = p["mode"]
    result = _ok_result(rec)
    path = p.get("path")
    if mode == "invalid_json":
        text = json.dumps(result, sort_keys=True, separators=(",", ":"))
        cut = text[: max(1, len(text) // 2)]
        return FaultOutcome(_with_result(rec, cut), detail={"mode": mode, "length": len(cut)})
    if mode == "extra_field":
        if not isinstance(result, dict):
            raise FaultNotApplicable("extra_field needs an object result")
        result["_unexpected"] = rng.randint(0, 999_999)
        return FaultOutcome(_with_result(rec, result), detail={"mode": mode})
    if mode == "drop_required":
        if not isinstance(result, dict) or not result:
            raise FaultNotApplicable("drop_required needs a non-empty object result")
        keys = sorted(result)
        key = str(path).lstrip("/") if path else keys[rng.randrange(len(keys))]
        if key not in result:
            raise FaultNotApplicable(f"no field {key!r} to drop")
        del result[key]
        return FaultOutcome(_with_result(rec, result), detail={"mode": mode, "dropped": key})
    # type_flip
    leaves = [(ptr, v) for ptr, v in _leaves(result)]
    if path:
        try:
            target = (str(path), _get(result, str(path)))
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise FaultNotApplicable(f"no value at {path!r}") from exc
    elif leaves:
        target = leaves[rng.randrange(len(leaves))]
    else:
        raise FaultNotApplicable("type_flip needs a value in the result")
    result = _set(result, target[0], _flip(target[1]))
    return FaultOutcome(_with_result(rec, result), detail={"mode": mode, "pointer": target[0]})


def _stale(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
           ctx: FaultContext) -> FaultOutcome:
    src = str(p["from"])
    if src == "previous_snapshot":
        age = 1
    elif src.startswith("age_steps:") and src[len("age_steps:"):].isdigit():
        age = int(src[len("age_steps:"):])
    else:
        raise ValueError("STALE_DATA.from must be previous_snapshot or age_steps:<n>")
    older = [h for h in ctx.history if h.get("status") == "ok"]
    if age < 1 or len(older) < age:
        raise FaultNotApplicable(f"no recorded result {age} step(s) older for {ctx.tool}")
    stale = older[-age]
    return FaultOutcome(_with_result(rec, copy.deepcopy(stale.get("result"))),
                        detail={"age_steps": age})


def _rate_limit(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
                ctx: FaultContext) -> FaultOutcome:
    burst = int(p["burst"])
    if burst < 1:
        raise ValueError("RATE_LIMIT.burst must be >= 1")
    payload = _error("RateLimitError", "HTTP 429 Too Many Requests", http_status=429,
                     retry_after_s=int(p["retry_after_s"]))
    return FaultOutcome(payload, extra_failures=burst - 1, detail={"burst": burst})


def _corrupt(rec: Mapping[str, Any], p: Mapping[str, Any], rng: random.Random,
             ctx: FaultContext) -> FaultOutcome:
    mode = p["mode"]
    result = _ok_result(rec)
    leaves = _leaves(result)
    if mode in ("numeric_perturb", "off_by_one"):
        nums = [(ptr, v) for ptr, v in leaves if _is_number(v)]
        if mode == "off_by_one":
            nums = [(ptr, v) for ptr, v in nums if isinstance(v, int)]
        if not nums:
            raise FaultNotApplicable(f"{mode} needs a numeric field in the result")
        ptr, v = nums[rng.randrange(len(nums))]
        sign = rng.choice((-1, 1))
        if mode == "off_by_one":
            new: Any = v + sign
        elif isinstance(v, int):
            new = v + sign * max(1, abs(v) * int(p["magnitude_ppm"]) // 1_000_000)
        else:
            new = v * (1 + sign * int(p["magnitude_ppm"]) / 1_000_000)
        return FaultOutcome(_with_result(rec, _set(result, ptr, new)),
                            detail={"mode": mode, "pointer": ptr})
    strings = [(ptr, v) for ptr, v in leaves if isinstance(v, str) and v]
    if len(strings) >= 2 and len({v for _, v in strings}) >= 2:
        i = rng.randrange(len(strings))
        choices = [j for j in range(len(strings)) if strings[j][1] != strings[i][1]]
        j = choices[rng.randrange(len(choices))]
        (pa, va), (pb, vb) = strings[i], strings[j]
        result = _set(_set(result, pa, vb), pb, va)
        return FaultOutcome(_with_result(rec, result),
                            detail={"mode": mode, "swapped": [pa, pb]})
    if strings:
        ptr, v = strings[0]
        return FaultOutcome(_with_result(rec, _set(result, ptr, v[::-1] if len(v) > 1 else v + v)),
                            detail={"mode": mode, "pointer": ptr})
    raise FaultNotApplicable("entity_swap needs string fields in the result")


_FAULTS = {
    "LATENCY_SPIKE": _latency,
    "TIMEOUT": _timeout,
    "PARTIAL_FAILURE": _partial,
    "MALFORMED_PAYLOAD": _malformed,
    "STALE_DATA": _stale,
    "RATE_LIMIT": _rate_limit,
    "SILENT_CORRUPTION": _corrupt,
}


def apply_fault(
    spec: FaultSpec,
    recorded: Mapping[str, Any],
    rng: random.Random,
    ctx: FaultContext | None = None,
) -> FaultOutcome:
    """Faulted TOOL_RESULT payload for a recorded one. Pure given the RNG state."""
    return _FAULTS[spec.fault_type](recorded, spec.params, rng, ctx or FaultContext("tool"))
