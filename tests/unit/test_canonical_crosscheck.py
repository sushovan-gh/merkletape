"""Property-based cross-check of MT-JCS against an independent RFC 8785 implementation."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from merkletape.core.canonical import MAX_SAFE_INTEGER, CanonicalizationError, canonicalize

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
