from __future__ import annotations

import pandas as pd
import pandas.testing as tm
import polars as pl
import pytest

import ibis


def _polars():
    return ibis.polars.connect()


@pytest.mark.parametrize(
    ("base", "exponent", "expected"),
    [
        pytest.param(2, 8, 256.0, id="int8-inferred"),
        pytest.param(2, 40, float(2**40), id="overflows-int32"),
        pytest.param(2, 62, float(2**62), id="fits-int64"),
        pytest.param(2, 63, float(2**63), id="overflows-int64"),
        pytest.param(2, -1, 0.5, id="negative-exponent"),
        pytest.param(-2, 3, -8.0, id="negative-base"),
        pytest.param(4, 0.5, 2.0, id="fractional-exponent"),
        pytest.param(2.0, 8, 256.0, id="float64-base"),
    ],
)
def test_pow_narrow_literal(base, exponent, expected):
    # https://github.com/ibis-project/ibis/issues/11740
    result = _polars().execute(ibis.literal(base).pow(exponent))
    assert result == expected


@pytest.mark.parametrize(
    ("base_type", "base", "exponent", "expected"),
    [
        pytest.param("int8", 2, 8, 256.0, id="int8"),
        pytest.param("int16", 2, 40, float(2**40), id="int16"),
        pytest.param("int32", 2, 40, float(2**40), id="int32"),
        pytest.param("uint8", 2, 8, 256.0, id="uint8"),
        pytest.param("uint16", 2, 20, float(2**20), id="uint16"),
    ],
)
def test_pow_explicit_narrow_literal(base_type, base, exponent, expected):
    expr = ibis.literal(base, type=base_type).pow(exponent)
    result = _polars().execute(expr)
    assert result == pytest.approx(expected)


def test_pow_float32_literal_result_stays_float32():
    # A float32 result that fits in float32 should stay finite, and one that
    # does not should be inf without raising on the cast back to float32.
    con = _polars()
    small = ibis.literal(2.0, type="float32").pow(8)
    assert small.type().is_float32()
    assert con.execute(small) == pytest.approx(256.0)

    large = ibis.literal(10.0, type="float32").pow(50)
    assert large.type().is_float32()
    assert con.execute(large) == float("inf")


def test_pow_float32_base_with_float64_exponent():
    # Polars keeps the base dtype, so a float32 literal base overflows to inf
    # even when the expression result is float64.
    expr = ibis.literal(10.0, type="float32").pow(ibis.literal(50.0))
    assert expr.type().is_float64()
    result = _polars().execute(expr)
    assert result == pytest.approx(10.0**50)


def test_pow_literal_base_matches_column_base():
    # Reproduction from https://github.com/ibis-project/ibis/issues/11740
    con = _polars()
    t = ibis.memtable({"base": [2], "exp": [8]})
    lit_base = ibis.literal(2)
    lit_exp = ibis.literal(8)
    assert lit_base.type().is_int8()

    expr = t.select(
        lit_base.pow(t.exp).name("lit_base_col_exp"),
        t.base.pow(lit_exp).name("col_base_lit_exp"),
        lit_base.pow(lit_exp).name("lit_base_lit_exp"),
        t.base.pow(t.exp).name("col_base_col_exp"),
    )
    result = con.execute(expr)
    expected = pd.DataFrame(
        {
            "lit_base_col_exp": [256.0],
            "col_base_lit_exp": [256.0],
            "lit_base_lit_exp": [256.0],
            "col_base_col_exp": [256.0],
        }
    )
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("dtype", "exponent"),
    [
        pytest.param("int8", 8, id="int8"),
        pytest.param("int16", 16, id="int16"),
        pytest.param("int32", 40, id="int32"),
        pytest.param("int64", 63, id="int64"),
        pytest.param("uint8", 8, id="uint8"),
    ],
)
def test_pow_integer_column_base(dtype, exponent):
    # A narrow integer column wraps in Polars pow the same way a narrow
    # literal does. The exponent is large enough that the power does not fit
    # in the base dtype. Both a literal exponent and a column exponent must
    # return the float64 value.
    pl_dtype = {
        "int8": pl.Int8,
        "int16": pl.Int16,
        "int32": pl.Int32,
        "int64": pl.Int64,
        "uint8": pl.UInt8,
    }[dtype]
    expected = float(2**exponent)
    t = ibis.memtable(
        pl.DataFrame(
            {
                "b": pl.Series([2], dtype=pl_dtype),
                "e": pl.Series([exponent], dtype=pl_dtype),
            }
        )
    )
    assert t.b.type() == ibis.dtype(dtype)
    assert t.b.pow(exponent).type().is_float64()
    assert t.b.pow(t.e).type().is_float64()

    con = _polars()
    assert con.execute(t.b.pow(exponent)).tolist() == [expected]
    assert con.execute(t.b.pow(t.e)).tolist() == [expected]


def test_pow_integer_column_negative_exponent():
    t = ibis.memtable(
        pl.DataFrame(
            {
                "b": pl.Series([2], dtype=pl.Int8),
                "e": pl.Series([-1], dtype=pl.Int8),
            }
        )
    )
    con = _polars()
    assert con.execute(t.b.pow(-1)).tolist() == [0.5]
    assert con.execute(t.b.pow(t.e)).tolist() == [0.5]
