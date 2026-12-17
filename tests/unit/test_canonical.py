import datetime
import decimal
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from merkletape.core.canonical import (
    MAX_SAFE_INTEGER,
    CanonicalizationError,
    canonical_str,
    canonicalize,
    format_number,
    loads,
    tag_bytes,
    tag_int,
    untag_bytes,
)

VECTOR_FILE = Path(__file__).parent.parent / "vectors" / "canonical_vectors.json"
VECTORS = json.loads(VECTOR_FILE.read_text())


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: c["name"])
def test_canonical_vectors(case: dict) -> None:
    assert canonical_str(json.loads(case["input"])) == case["canonical"]


@pytest.mark.parametrize(("text", "expected"), VECTORS["numbers"])
def test_number_vectors(text: str, expected: str) -> None:
    assert format_number(float(text)) == expected


def test_keys_sorted_by_utf16_code_units_not_code_points() -> None:
    # U+1F600 (surrogates D83D DE00) sorts before U+FB33 in UTF-16, after it in code points.
    obj = {"\ufb33": 1, "\U0001f600": 2}
    assert canonical_str(obj) == '{"\U0001f600":2,"\ufb33":1}'


def test_utf8_output_no_whitespace() -> None:
    assert canonicalize({"k": "é", "a": [1, 2]}) == '{"a":[1,2],"k":"é"}'.encode()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.0])
def test_rejects_nan_inf_negative_zero(bad: float) -> None:
    with pytest.raises(CanonicalizationError):
        canonicalize({"x": bad})


def test_integer_range_and_tagging() -> None:
    assert canonicalize(MAX_SAFE_INTEGER) == str(MAX_SAFE_INTEGER).encode()
    assert canonicalize(-MAX_SAFE_INTEGER) == str(-MAX_SAFE_INTEGER).encode()
    for big in (MAX_SAFE_INTEGER + 1, -(MAX_SAFE_INTEGER + 1), 10**30):
        with pytest.raises(CanonicalizationError):
            canonicalize(big)
    assert canonical_str(tag_int(10**30)) == '{"$int":"1000000000000000000000000000000"}'


def test_bytes_tagging_roundtrip() -> None:
    tagged = tag_bytes(b"\x00\xffmerkle")
    assert tagged == {"$bytes": "AP9tZXJrbGU"}
    assert untag_bytes(tagged) == b"\x00\xffmerkle"


@pytest.mark.parametrize(
    "bad",
    [
        (1, 2),
        {1, 2},
        b"raw",
        decimal.Decimal("1.5"),
        datetime.datetime(2026, 1, 1),
        object(),
    ],
    ids=["tuple", "set", "bytes", "decimal", "datetime", "object"],
)
def test_rejects_python_specific_types(bad: object) -> None:
    with pytest.raises(CanonicalizationError):
        canonicalize({"x": bad})


def test_rejects_non_string_keys() -> None:
    with pytest.raises(CanonicalizationError):
        canonicalize({1: "a"})


def test_rejects_lone_surrogates() -> None:
    with pytest.raises(CanonicalizationError):
        canonicalize("\ud800")
    with pytest.raises(CanonicalizationError):
        canonicalize({"\udc00": 1})


def test_header_mode_rejects_floats_anywhere() -> None:
    canonicalize({"a": [1, {"b": 2}]}, allow_floats=False)
    with pytest.raises(CanonicalizationError, match="float"):
        canonicalize({"a": [1, {"b": 2.5}]}, allow_floats=False)
    with pytest.raises(CanonicalizationError, match="float"):
        canonicalize({"a": 1.0}, allow_floats=False)


def test_bool_is_not_int() -> None:
    assert canonicalize([True, False, 1, 0]) == b"[true,false,1,0]"


def test_strict_parse_rejects_duplicates_and_constants() -> None:
    with pytest.raises(CanonicalizationError, match="duplicate"):
        loads('{"a":1,"a":2}')
    for text in ("NaN", "[Infinity]", '{"x":-Infinity}'):
        with pytest.raises(CanonicalizationError):
            loads(text)
    with pytest.raises(CanonicalizationError):
        loads(b"\xff\xfe")
    with pytest.raises(CanonicalizationError):
        loads("{not json")


# Cross-check against an independent RFC 8785 implementation.
rfc8785 = pytest.importorskip("rfc8785")

finite_floats = st.floats(allow_nan=False, allow_infinity=False).filter(
    lambda f: not (f == 0.0 and str(f).startswith("-"))
)
safe_ints = st.integers(min_value=-MAX_SAFE_INTEGER, max_value=MAX_SAFE_INTEGER)
json_values = st.recursive(
    st.none() | st.booleans() | safe_ints | finite_floats | st.text(),
    lambda children: st.lists(children, max_size=5)
    | st.dictionaries(st.text(max_size=8), children, max_size=5),
    max_leaves=25,
)


@settings(max_examples=400, deadline=None)
@given(finite_floats)
def test_numbers_match_independent_jcs(value: float) -> None:
    assert canonicalize(value) == rfc8785.dumps(value)


@settings(max_examples=300, deadline=None)
@given(json_values)
def test_documents_match_independent_jcs(value: object) -> None:
    try:
        expected = rfc8785.dumps(value)
    except Exception:  # the reference rejects it (for example a lone surrogate)
        with pytest.raises(CanonicalizationError):
            canonicalize(value)
        return
    assert canonicalize(value) == expected
