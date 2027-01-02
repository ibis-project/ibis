from __future__ import annotations

import pandas as pd
import pandas.testing as tm
import pytest

import ibis


def test_divide_precision(con):
    df = pd.DataFrame({"a": [10, 20, 30], "b": [2, 3, 4], "c": [5, 10, 15]})

    t = ibis.memtable(df)

    expr = (t.a + t.b) * t.c - t.a / t.b

    actual = con.execute(expr).squeeze()

    expected = pd.Series([55.0, 223.333, 502.5])

    tm.assert_series_equal(
        actual, expected, check_exact=False, check_names=False, atol=0.001
    )


@pytest.mark.parametrize(
    ("method", "how", "expected"),
    [
        ("var", "sample", [8.0, None, None]),
        ("std", "sample", [8.0**0.5, None, None]),
        ("var", "pop", [4.0, 0.0, None]),
        ("std", "pop", [2.0, 0.0, None]),
    ],
)
def test_variance_of_single_value(con, method, how, expected):
    t = ibis.memtable(
        {"g": ["a", "a", "b", "c"], "x": [1.0, 5.0, 3.0, None]},
        schema={"g": "string", "x": "float64"},
    )

    expr = t.group_by("g").agg(r=getattr(t.x, method)(how=how)).order_by("g")
    assert con.to_pyarrow(expr)["r"].to_pylist() == pytest.approx(expected)

    expr = getattr(t.x, method)(how=how, where=t.g == "b")
    assert con.to_pyarrow(expr).as_py() == expected[1]
