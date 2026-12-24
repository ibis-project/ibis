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


@pytest.mark.parametrize("dialect", ["trino", "athena"])
@pytest.mark.parametrize(
    "col",
    [
        "s",
        "m",
        "a",
    ],
    ids=["struct", "map", "array"],
)
def test_trino_cast_nested_to_string(dialect, col):
    t = ibis.table(
        {
            "s": "struct<k: string>",
            "m": "map<string, int64>",
            "a": "array<int64>",
            "k": "string",
        },
        name="t",
    )

    cast_sql = ibis.to_sql(t.select(out=t[col].cast("string")), dialect=dialect)
    assert f'JSON_FORMAT(CAST("t0"."{col}" AS JSON))' in cast_sql

    try_cast_sql = ibis.to_sql(t.select(out=t[col].try_cast("string")), dialect=dialect)
    assert f'JSON_FORMAT(TRY_CAST("t0"."{col}" AS JSON))' in try_cast_sql


@pytest.mark.parametrize("dialect", ["trino", "athena"])
def test_trino_cast_constructed_struct_to_string(dialect):
    t = ibis.table({"k": "string"}, name="t")
    sql = ibis.to_sql(
        t.select(a=ibis.struct({"k": t.k}).cast("string")), dialect=dialect
    )
    assert (
        'JSON_FORMAT(CAST(TRY_CAST(ROW("t0"."k") AS ROW("k" VARCHAR)) AS JSON))' in sql
    )


@pytest.mark.parametrize("dialect", ["trino", "athena"])
def test_trino_cast_non_nested_to_string_unchanged(dialect):
    t = ibis.table({"i": "int64", "j": "json"}, name="t")
    assert 'CAST("t0"."i" AS VARCHAR)' in ibis.to_sql(
        t.select(out=t.i.cast("string")), dialect=dialect
    )
    assert 'CAST("t0"."j" AS VARCHAR)' in ibis.to_sql(
        t.select(out=t.j.cast("string")), dialect=dialect
    )
