from __future__ import annotations

import pytest
import sqlglot as sg

import ibis
from ibis import _
from ibis.backends import _get_backend_names
from ibis.backends.sql.dialects import Trino


def test_window_with_row_number_compiles():
    # GH #8058: the add_order_by_to_empty_ranking_window_functions rule was
    # matching on `RankBase` subclasses with a pattern expecting an `arg`
    # attribute, which is not present on `RowNumber`
    expr = (
        ibis.memtable({"a": range(30)})
        .mutate(id=ibis.row_number())
        .sample(fraction=0.25, seed=0)
        .mutate(is_test=_.id.isin(_.id))
        .filter(~_.is_test)
    )
    assert ibis.to_sql(expr)


def test_transpile_join():
    (result,) = sg.transpile(
        "SELECT * FROM t1 JOIN t2 ON x = y", read="duckdb", write=Trino
    )
    assert "CROSS JOIN" not in result


@pytest.mark.parametrize("dialect", sorted(_get_backend_names(exclude=("polars",))))
def test_to_sql_knows_every_sql_backend(dialect):
    # `ibis.to_sql` looks the dialect up on `ibis.backends.sql.compilers`, so
    # every SQL backend's compiler module has to be imported there
    expr = ibis.table({"a": "int64"}, name="t")
    assert ibis.to_sql(expr, dialect=dialect)


_t = ibis.table(
    {
        "s": "string",
        "a": "array<int64>",
        "m": "map<string, int64>",
        "mi": "map<int64, int64>",
        "i": "int64",
    },
    name="t",
)


@pytest.mark.parametrize(
    ("dialect", "expr", "expected"),
    [
        pytest.param(
            "datafusion",
            _t.s.re_extract(r"(\d+)", 1),
            ')[2] AS "x"',
            id="datafusion-re_extract",
        ),
        pytest.param(
            "postgres",
            _t.s.re_extract(r"(\d+)", 1),
            ") )[2] ELSE NULL END",
            id="postgres-re_extract",
        ),
        pytest.param(
            "postgres",
            _t.s.argmin(_t.i),
            ')[1] AS "x"',
            id="postgres-argmin",
        ),
        pytest.param(
            "clickhouse",
            _t.s.re_extract(r"(\d+)", 1),
            "')'))[2]",
            id="clickhouse-re_extract",
        ),
        pytest.param(
            "clickhouse",
            _t.a[1],
            "[CASE WHEN 1 >= 0 THEN 2 ELSE 1 END]",
            id="clickhouse-array_index",
        ),
        pytest.param(
            "clickhouse",
            _t.a[-1],
            "[CASE WHEN -1 >= 0 THEN 0 ELSE -1 END]",
            id="clickhouse-array_index-negative",
        ),
        pytest.param(
            "clickhouse",
            _t.a[_t.i],
            '[CASE WHEN "t0"."i" >= 0 THEN "t0"."i" + 1 ELSE "t0"."i" END]',
            id="clickhouse-array_index-column",
        ),
        pytest.param(
            "clickhouse",
            _t.mi[1],
            'THEN "t0"."mi"[1] ELSE NULL',
            id="clickhouse-map_getitem",
        ),
        pytest.param(
            "clickhouse",
            _t.mi.get(1, 0),
            'THEN "t0"."mi"[1] ELSE 0',
            id="clickhouse-map_get",
        ),
        pytest.param(
            "datafusion",
            _t.m.get("k", 0),
            """MAP_EXTRACT("t0"."m", 'k')[1]""",
            id="datafusion-map_get",
        ),
    ],
)
def test_subscripts_do_not_depend_on_sqlglot_index_offset(dialect, expr, expected):
    # These subscripts are already written in the target dialect's indexing (or
    # are map keys), so they must not be shifted by sqlglot, whose ClickHouse
    # INDEX_OFFSET changed in 27.14 and whose implicit Bracket offset handling
    # changed in 30.41
    sql = " ".join(ibis.to_sql(expr.name("x"), dialect=dialect).split())
    assert expected in sql
