from __future__ import annotations

import pytest

import ibis


@pytest.fixture(scope="module")
def con():
    return ibis.sqlite.connect()


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (ibis.literal("abc123").re_extract(r"[0-9]+", 0), "123"),
        (ibis.literal("ab").re_extract(r"((a)(b))", 2), "a"),
        # like the other backends, padding never truncates
        (ibis.literal("abcdef").lpad(3, "xy"), "abcdef"),
        (ibis.literal("abcdef").rpad(3, "xy"), "abcdef"),
        (ibis.literal("a").lpad(5, "xy"), "xyxya"),
        (ibis.literal("a").rpad(5, "xy"), "axyxy"),
    ],
)
def test_string_functions(con, expr, expected):
    assert con.execute(expr) == expected


@pytest.mark.parametrize("method", ["var", "std"])
def test_sample_variance_of_single_row_is_null(con, method):
    t = ibis.memtable({"g": ["a", "b", "b"], "x": [1.0, 2.0, 4.0]})
    expr = t.group_by("g").agg(result=getattr(t.x, method)()).order_by("g")

    result = con.execute(expr)

    assert result.result.isna().tolist() == [True, False]
