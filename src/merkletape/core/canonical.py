"""MT-JCS: the RFC 8785 (JSON Canonicalization Scheme) profile used for every hashed object.

Profile rules (docs/architecture.md section 2.1):

* UTF-8 output, no whitespace, lone surrogates rejected.
* Object keys sorted by UTF-16 code units; duplicate keys rejected on parse.
* Integers must lie in +/-(2**53 - 1); larger values must be tagged as {"$int": "<decimal>"}.
* Non-integral numbers use the ECMAScript Number.prototype.toString algorithm.
* NaN, Infinity and -0 are rejected. Hashed headers may not contain floats at all.
* Only dict (str keys), list, str, int, float, bool and None are accepted. Tuples, sets,
  bytes, datetimes, Decimals and other types raise CanonicalizationError; there is no
  repr() fallback.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any

MAX_SAFE_INTEGER = 2**53 - 1


class CanonicalizationError(ValueError):
    """Raised when a value cannot be represented in MT-JCS."""


def canonicalize(value: Any, *, allow_floats: bool = True) -> bytes:
    """Return the MT-JCS byte encoding of a value.

    allow_floats=False is used for hashed headers, which must never contain floats.
    """
    parts: list[str] = []
    _emit(value, parts, allow_floats, "")
    text = "".join(parts)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalizationError("string contains a lone surrogate") from exc


def canonical_str(value: Any, *, allow_floats: bool = True) -> str:
    """Like canonicalize() but returns str."""
    return canonicalize(value, allow_floats=allow_floats).decode("utf-8")


def _emit(value: Any, out: list[str], allow_floats: bool, path: str) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif type(value) is int:
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalizationError(
                f"integer out of the safe range at {path or '/'}; tag it as $int"
            )
        out.append(str(value))
    elif type(value) is float:
        if not allow_floats:
            raise CanonicalizationError(f"float not allowed in a hashed header at {path or '/'}")
        out.append(format_number(value))
    elif type(value) is str:
        out.append(_quote(value))
    elif type(value) is list:
        out.append("[")
        for i, item in enumerate(value):
            if i:
                out.append(",")
            _emit(item, out, allow_floats, f"{path}/{i}")
        out.append("]")
    elif type(value) is dict:
        for key in value:
            if type(key) is not str:
                raise CanonicalizationError(f"object key {key!r} at {path or '/'} is not a string")
        keys = sorted(value, key=_utf16_sort_key)
        out.append("{")
        for i, key in enumerate(keys):
            if i:
                out.append(",")
            out.append(_quote(key))
            out.append(":")
            _emit(value[key], out, allow_floats, f"{path}/{escape_pointer(key)}")
        out.append("}")
    else:
        raise CanonicalizationError(
            f"unsupported type {type(value).__name__} at {path or '/'}; convert it to JSON first"
        )


def _utf16_sort_key(key: str) -> bytes:
    # Big-endian UTF-16 bytes compare exactly like UTF-16 code units.
    return key.encode("utf-16-be", errors="surrogatepass")


def _quote(text: str) -> str:
    # Python's encoder with ensure_ascii=False escapes exactly the RFC 8785 set:
    # quote, backslash, the short forms \b \f \n \r \t, other C0 controls as lowercase \u00xx.
    return json.dumps(text, ensure_ascii=False)


def format_number(value: float) -> str:
    """Serialize a finite float with the ECMAScript Number.prototype.toString algorithm."""
    if math.isnan(value) or math.isinf(value):
        raise CanonicalizationError("NaN and Infinity are not valid JSON numbers")
    if value == 0.0:
        if math.copysign(1.0, value) < 0:
            raise CanonicalizationError("-0 is rejected; normalize it to 0 explicitly")
        return "0"
    sign = "-" if value < 0 else ""
    # repr() yields the shortest digit string that round-trips, as ECMAScript requires.
    text = repr(abs(value))
    if "e" in text:
        mantissa, exp_text = text.split("e")
        exponent = int(exp_text)
    else:
        mantissa, exponent = text, 0
    int_part, _, frac_part = mantissa.partition(".")
    all_digits = int_part + frac_part
    stripped = all_digits.lstrip("0")
    leading_zeros = len(all_digits) - len(stripped)
    digits = stripped.rstrip("0")
    k = len(digits)
    n = len(int_part) + exponent - leading_zeros
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        exp_sign = "+" if e >= 0 else "-"
        head = digits if k == 1 else digits[0] + "." + digits[1:]
        body = f"{head}e{exp_sign}{abs(e)}"
    return sign + body


def escape_pointer(token: str) -> str:
    """Escape one RFC 6901 JSON Pointer reference token."""
    return token.replace("~", "~0").replace("/", "~1")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, val in pairs:
        if key in result:
            raise CanonicalizationError(f"duplicate object key {key!r}")
        result[key] = val
    return result


def _reject_constant(name: str) -> Any:
    raise CanonicalizationError(f"{name} is not a valid JSON number")


def normalized(value: Any) -> Any:
    """The value exactly as a replay would serve it (canonical round trip: sorted keys, plain
    JSON types). Recording hands this to the agent so both modes see identical objects."""
    return loads(canonicalize(value))


def loads(data: str | bytes) -> Any:
    """Strict JSON parse: rejects duplicate keys, NaN/Infinity and invalid UTF-8."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CanonicalizationError("input is not valid UTF-8") from exc
    try:
        return json.loads(
            data, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise CanonicalizationError(f"invalid JSON: {exc}") from exc


def tag_int(value: int) -> dict[str, str]:
    """Encode an integer outside the safe range as {"$int": "<decimal>"}."""
    return {"$int": str(value)}


def encode_int(value: int) -> int | dict[str, str]:
    """Plain int inside the safe range, otherwise the {"$int": ...} tag (e.g. epoch ns)."""
    return value if abs(value) <= MAX_SAFE_INTEGER else tag_int(value)


def decode_int(value: Any) -> int:
    """Inverse of encode_int(); raises CanonicalizationError for anything else."""
    if type(value) is int:
        return value
    if (
        isinstance(value, dict)
        and set(value) == {"$int"}
        and isinstance(value["$int"], str)
        and value["$int"].lstrip("-").isdigit()
    ):
        return int(value["$int"])
    raise CanonicalizationError(f"not an integer or $int tag: {value!r}")


def is_int_value(value: Any) -> bool:
    try:
        decode_int(value)
    except CanonicalizationError:
        return False
    return True


def tag_bytes(data: bytes) -> dict[str, str]:
    """Encode binary data as {"$bytes": "<base64url, no padding>"}."""
    return {"$bytes": base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")}


def untag_bytes(obj: dict[str, str]) -> bytes:
    text = obj["$bytes"]
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
