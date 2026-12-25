from __future__ import annotations

import pytest
import sqlglot as sg
from pytest import param

import ibis
from ibis.backends.sql.dialects import Flink


def test_sum(simple_table, assert_sql):
    expr = simple_table.a.sum()
    assert_sql(expr)


def test_count_star(simple_table, assert_sql):
    expr = simple_table.group_by(simple_table.i).size()
    assert_sql(expr)


@pytest.mark.parametrize(
    "unit",
    [
        param("ms", id="timestamp_ms"),
        param("s", id="timestamp_s"),
    ],
)
def test_timestamp_from_unix(simple_table, unit, assert_sql):
    expr = simple_table.d.as_timestamp(unit)
    assert_sql(expr)


def test_complex_projections(simple_table, assert_sql):
    expr = (
        simple_table.group_by(["a", "c"])
        .aggregate(the_sum=simple_table.b.sum())
        .group_by("a")
        .aggregate(mad=lambda x: x.the_sum.abs().mean())
    )
    assert_sql(expr)


def test_filter(simple_table, assert_sql):
    expr = simple_table.filter(
        ((simple_table.c > 0) | (simple_table.c < 0)) & simple_table.g.isin(["A", "B"])
    )
    assert_sql(expr)


@pytest.mark.parametrize(
    "kind",
    [
        "year",
        "quarter",
        "month",
        "week_of_year",
        "day_of_year",
        "day",
        "hour",
        "minute",
        "second",
    ],
)
def test_extract_fields(simple_table, kind, assert_sql):
    expr = getattr(simple_table.i, kind)().name("tmp")
    assert_sql(expr)


def test_complex_groupby_aggregation(simple_table, assert_sql):
    keys = [simple_table.i.year().name("year"), simple_table.i.month().name("month")]
    b_unique = simple_table.b.nunique()
    expr = simple_table.group_by(keys).aggregate(
        total=simple_table.count(), b_unique=b_unique
    )
    assert_sql(expr)


def test_simple_filtered_agg(simple_table, assert_sql):
    expr = simple_table.b.nunique(where=simple_table.g == "A")
    assert_sql(expr)


def test_complex_filtered_agg(simple_table, assert_sql):
    expr = simple_table.group_by("b").aggregate(
        total=simple_table.count(),
        avg_a=simple_table.a.mean(),
        avg_a_A=simple_table.a.mean(where=simple_table.g == "A"),
        avg_a_B=simple_table.a.mean(where=simple_table.g == "B"),
    )
    assert_sql(expr)


def test_value_counts(simple_table, assert_sql):
    expr = simple_table.i.year().value_counts()
    assert_sql(expr)


def test_having(simple_table, assert_sql):
    expr = (
        simple_table.group_by("g")
        .having(simple_table.count() >= 1000)
        .aggregate(simple_table.b.sum().name("b_sum"))
    )
    assert_sql(expr)


def test_timestamp_cast_to_seconds_respects_unit():
    expr = ibis.now()
    compiled = ibis.to_sql(expr.cast("timestamp('s')"), dialect="flink")
    assert "yyyy-MM-dd HH:mm:ss.SSS" not in compiled


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        param("SELECT map('a', 1, 'b', 2)", "SELECT MAP['a', 1, 'b', 2]", id="pairs"),
        param(
            "SELECT map_from_arrays(array('a', 'b'), array(1, 2))",
            "SELECT MAP['a', 1, 'b', 2]",
            id="arrays",
        ),
        param(
            # Flink rejects this; pairing up the entries of `MAP[...]` would
            # drop the unmatched key instead
            "SELECT map_from_arrays(array('a', 'b'), array(1))",
            "SELECT MAP_FROM_ARRAYS(ARRAY['a', 'b'], ARRAY[1])",
            id="mismatched_lengths",
        ),
        param(
            "SELECT map_from_arrays(ks, vs) FROM t",
            "SELECT MAP_FROM_ARRAYS(ks, vs) FROM t",
            id="columns",
        ),
    ],
)
def test_transpile_map(sql, expected):
    assert sg.parse_one(sql, read="spark").sql(Flink) == expected
