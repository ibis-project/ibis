"""Python(name) memtable injection behavior not covered by the shared suite."""

from __future__ import annotations

import pytest

import ibis
import ibis.common.exceptions as com
from ibis.backends.chdb import _memtables


def test_memtable_self_join_reexports(mem):
    # both sides of a self join must see the full data from one registration
    t = ibis.memtable({"x": [1, 2, 3]})
    expr = t.join(t.view(), "x")
    assert mem.execute(expr.count()) == 3


def test_two_memtables_one_query(mem):
    a = ibis.memtable({"x": [1, 2]})
    b = ibis.memtable({"x": [3, 4]})
    expr = a.union(b).order_by("x")
    assert mem.execute(expr)["x"].tolist() == [1, 2, 3, 4]


def test_create_view_over_memtable_raises(mem):
    # fail up front rather than when the view is queried
    t = ibis.memtable({"x": [1, 2, 3]})
    with pytest.raises(com.UnsupportedOperationError, match="create_table"):
        mem.create_view("v", t)
    assert "v" not in mem.list_tables()


def test_memtable_cleaned_up_after_finalize(mem):
    # chdb is notyet on the shared test_memtable_cleanup, so this is the only
    # coverage that finalizers unregister the injected name
    t = ibis.memtable({"x": [1, 2, 3]})
    name = t.op().name
    mem.execute(t.count())
    assert name in vars(_memtables)
    mem._make_memtable_finalizer(name)()
    assert name not in vars(_memtables)


@pytest.mark.parametrize(
    "name", ["_query", "sql", "query", "format", "Optional", "StreamingResult"]
)
def test_external_tables_reject_reserved_names(mem, name):
    # chDB resolves Python(name) from the frame that issues the query
    with pytest.raises(com.IbisInputError, match=name):
        mem.raw_sql(f"SELECT * FROM Python({name})", external_tables={name: {"a": [1]}})
    assert mem.execute(ibis.memtable({"a": [1, 2]}).a.sum()) == 3


def test_external_table_named_globals(mem):
    result = mem.raw_sql(
        "SELECT * FROM Python(globals)", external_tables={"globals": {"a": [1]}}
    )
    assert str(result) == "1\n"
    assert mem.execute(ibis.memtable({"a": [1, 2]}).a.sum()) == 3
