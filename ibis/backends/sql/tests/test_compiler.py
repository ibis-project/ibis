from __future__ import annotations

import pytest
import sqlglot as sg

import ibis
import ibis.expr.datatypes as dt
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


@pytest.mark.parametrize("dialect", ["trino", "athena"])
def test_trino_cast_nested_to_string(dialect):
    t = ibis.table(
        {"k": "string", "m": "map<string, int64>", "a": "array<int64>"},
        name="t",
    )

    struct_sql = ibis.to_sql(
        t.select(x=ibis.struct({"k": t.k}).cast("string")), dialect=dialect
    )
    assert "JSON_FORMAT(CAST(" in struct_sql
    assert "AS JSON))" in struct_sql
    assert "AS VARCHAR)" not in struct_sql

    map_sql = ibis.to_sql(t.select(x=t.m.cast("string")), dialect=dialect)
    assert 'JSON_FORMAT(CAST("t0"."m" AS JSON))' in map_sql

    array_sql = ibis.to_sql(t.select(x=t.a.cast("string")), dialect=dialect)
    assert 'JSON_FORMAT(CAST("t0"."a" AS JSON))' in array_sql

    bounded_sql = ibis.to_sql(
        t.select(x=t.m.cast(dt.String(length=10))), dialect=dialect
    )
    assert 'CAST(JSON_FORMAT(CAST("t0"."m" AS JSON)) AS VARCHAR(10))' in bounded_sql
