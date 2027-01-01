from __future__ import annotations

import datetime
import decimal
import pickle
import re

import pytest
from pytest import param

import ibis
import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
import ibis.expr.operations as ops
import ibis.expr.schema as sch
import ibis.expr.types as ir
import ibis.selectors as s
from ibis import _
from ibis.common.annotations import ValidationError
from ibis.common.deferred import Deferred
from ibis.common.exceptions import ExpressionError, IntegrityError, RelationError
from ibis.expr import api
from ibis.expr.rewrites import simplify
from ibis.expr.tests.test_newrels import join_tables
from ibis.expr.types import Column, Table
from ibis.tests.util import assert_equal, assert_pickle_roundtrip


@pytest.fixture
def set_ops_schema_top():
    return [("key", "string"), ("value", "double")]


@pytest.fixture
def set_ops_schema_bottom():
    return [("key", "string"), ("key2", "string"), ("value", "double")]


@pytest.fixture
def setops_table_foo(set_ops_schema_top):
    return ibis.table(set_ops_schema_top, "foo")


@pytest.fixture
def setops_table_bar(set_ops_schema_top):
    return ibis.table(set_ops_schema_top, "bar")


@pytest.fixture
def setops_table_baz(set_ops_schema_bottom):
    return ibis.table(set_ops_schema_bottom, "baz")


@pytest.fixture
def setops_relation_error_message():
    return "Table schemas must be equal for set operations"


def test_empty_schema():
    table = api.table([], "foo")
    assert not table.schema()


def test_columns(con):
    t = con.table("alltypes")
    result = t.columns
    expected = ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k")
    assert result == expected


def test_view_new_relation(table):
    # For assisting with self-joins and other self-referential operations
    # where we need to be able to treat instances of the same Table as
    # semantically distinct
    #
    # This thing is not exactly a projection, since it has no semantic
    # meaning when it comes to execution
    tview1 = table.view()
    tview2 = table.view()
    tview2_ = tview2.view()

    node1 = tview1.op()
    node2 = tview2.op()
    node2_ = tview2_.op()

    assert isinstance(node1, ops.SelfReference)
    assert isinstance(node2, ops.SelfReference)
    assert node1.parent is node2.parent
    assert node1 != node2
    assert node2_ is node2


def test_select_using_selector(table):
    expr = table.select(s.numeric())
    expected = table.select(
        table.a,
        table.b,
        table.c,
        table.d,
        table.e,
        table.f,
    )
    assert expr.equals(expected)


def test_table_tab_completion():
    table = ibis.table({"a": "int", "b": "int", "for": "int", "with spaces": "int"})
    # Only valid python identifiers in getattr tab completion
    attrs = set(dir(table))
    assert {"a", "b"}.issubset(attrs)
    assert {"for", "with spaces"}.isdisjoint(attrs)
    # All columns in getitem tab completion
    items = set(table._ipython_key_completions_())
    assert items.issuperset(table.columns)


def test_getitem_str(table):
    for k in table.columns:
        col = table[k]
        assert isinstance(col, Column)
        assert col.get_name() == k


def test_getitem_int(table):
    for i, k in enumerate(table.columns):
        coli = table[i]
        cols = table[k]
        assert_equal(coli, cols)


def test_getitem_attribute(table):
    result = table.a
    assert_equal(result, table["a"])

    # Project and add a name that conflicts with a Table built-in attribute
    view = table.mutate(schema=table.a)
    assert not isinstance(view.schema, Column)


def test_getitem_list_of_str_acts_as_select(table):
    cols = ["f", "a", "h"]

    proj = table[cols]
    assert isinstance(proj, Table)
    assert isinstance(proj.op(), ops.Project)

    assert proj.schema().names == tuple(cols)
    for c in cols:
        expr = proj[c]
        assert isinstance(expr, type(table[c]))


def test_getitem_list_of_str_and_int(table):
    cols = ["f", 0, "h"]
    exp = table.select("f", "a", "h")
    proj = table[cols]
    assert_equal(proj, exp)


def test_getitem_slice(table):
    expr1 = table[:5]
    expr2 = table[:5:1]
    expr3 = table[5:]
    assert_equal(expr1, table.limit(5))
    assert_equal(expr1, expr2)
    assert_equal(expr3, table.limit(None, offset=5))

    expr1 = table[2:7]
    expr2 = table[2:7:1]
    expr3 = table[2::1]
    assert_equal(expr1, table.limit(5, offset=2))
    assert_equal(expr1, expr2)
    assert_equal(expr3, table.limit(None, offset=2))


@pytest.mark.parametrize("step", [-1, 0, 2])
def test_getitem_invalid_slice(table, step):
    with pytest.raises(ValueError):
        table[:5:step]


def test_getitem_missing_column(table):
    with pytest.raises(com.IbisTypeError, match="oops"):
        table["oops"]


def test_getitem_scalar(table):
    with pytest.warns(FutureWarning):
        actual = table[ibis.literal("foo")]
    expected = table.select(ibis.literal("foo"))
    assert_equal(expected, actual)


def test_getitem_scalars(table):
    with pytest.warns(FutureWarning):
        actual = table[[ibis.literal("foo"), ibis.literal("bar")]]
    expected = table.select(
        ibis.literal(
            "foo",
        ),
        ibis.literal("bar"),
    )
    assert_equal(expected, actual)


def test_getitem_column(table):
    with pytest.warns(FutureWarning):
        actual = table[table.a]
    expected = table.select("a")
    assert_equal(expected, actual)


def test_getitem_columns(table):
    with pytest.warns(FutureWarning):
        actual = table[[table.a, table.b]]
    expected = table.select("a", "b")
    assert_equal(expected, actual)


def test_getitem_deferred(table):
    with pytest.warns(FutureWarning):
        actual = table[ibis._.a]
    expected = table.select("a")
    assert_equal(expected, actual)


def test_getitem_deferreds(table):
    with pytest.warns(FutureWarning):
        actual = table[[ibis._.a, ibis._.b]]
    expected = table.select("a", "b")
    assert_equal(expected, actual)


def test_getitem_callable(table):
    with pytest.warns(FutureWarning):
        actual = table[lambda t: t.a]
    expected = table.select("a")
    assert_equal(expected, actual)


def test_getitem_callables(table):
    with pytest.warns(FutureWarning):
        actual = table[[lambda t: t.a, lambda t: t.b]]
    expected = table.select("a", "b")
    assert_equal(expected, actual)


def test_getitem_as_select_warns(table):
    sel = table.select(table, table.a.name("foo"))
    with pytest.warns(FutureWarning):
        gi1 = table[table, table["a"].name("foo")]
    with pytest.warns(FutureWarning):
        gi2 = table[[table, table["a"].name("foo")]]
    assert_equal(gi1, sel)
    assert_equal(gi2, sel)


def test_getitem_of_selector_warns(table):
    sel = table.select(s.numeric())
    with pytest.warns(FutureWarning):
        gi = table[s.numeric()]
    assert_equal(gi, sel)


def test_getitem_as_filter_warns(table):
    fil = table.filter(table.a > 10, table.a < 20)
    with pytest.warns(FutureWarning):
        gi1 = table[table.a > 10, table.a < 20]
    with pytest.warns(FutureWarning):
        gi2 = table[[table.a > 10, table.a < 20]]
    assert_equal(gi1, fil)
    assert_equal(gi2, fil)


def test_getattr_missing_column(table):
    with pytest.raises(AttributeError, match="oops"):
        table.oops  # noqa: B018


def test_typo_method_name_recommendation(table):
    with pytest.raises(AttributeError, match="order_by"):
        table.sort("a")

    # Existing columns take precedence over raising an error
    # for a common method typo
    table2 = table.rename(sort="a")
    assert isinstance(table2.sort, Column)


def test_projection_no_list(table):
    expr = (table.f * 2).name("bar")
    result = table.select(expr)
    expected = table.select([expr])
    assert_equal(result, expected)


def test_projection_with_exprs(table):
    # unnamed expr to test
    mean_diff = (table["a"] - table["c"]).mean()

    col_exprs = [table["b"].log().name("log_b"), mean_diff.name("mean_diff")]

    proj = table.select(col_exprs + ["g"])
    schema = proj.schema()
    assert schema.names == ("log_b", "mean_diff", "g")
    assert schema.types == (dt.double, dt.double, dt.string)

    # Test with unnamed expr
    proj = table.select(["g", table["a"] - table["c"]])
    schema = proj.schema()
    assert schema.names == ("g", "Subtract(a, c)")
    assert schema.types == (dt.string, dt.int64)


def test_projection_duplicate_names(table):
    with pytest.raises(com.IbisInputError, match="Duplicate column name 'c'"):
        table.select([table.c, table.c])


def test_projection_sort_keys_errors(table):
    """Forbid using `asc`/`desc` in selections"""
    with pytest.raises(ValidationError):
        table.select([table.c.desc()])

    with pytest.raises(ValidationError):
        table.mutate(new=table.c.asc())


def test_projection_invalid_root():
    schema1 = {"foo": "double", "bar": "int32"}

    left = api.table(schema1, name="foo")
    right = api.table(schema1, name="bar")

    exprs = [right["foo"], right["bar"]]
    with pytest.raises(IntegrityError):
        left.select(exprs)


def test_projection_with_star_expr(table):
    new_expr = (table["a"] * 5).name("bigger_a")

    t = table

    # it lives!
    proj = t.select(t, new_expr)
    repr(proj)

    ex_names = table.schema().names + ("bigger_a",)
    assert proj.schema().names == ex_names

    # cannot pass an invalid table expression
    t2 = t.aggregate([t["a"].sum().name("sum(a)")], by=["g"])
    with pytest.raises(IntegrityError):
        t.select(t2)
    # TODO: there may be some ways this can be invalid


def test_projection_mutate_analysis_bug(con):
    # GH #549

    t = con.table("airlines")

    filtered = t.filter(t.depdelay.notnull())
    leg = ibis.literal("-").join([t.origin, t.dest])
    mutated = filtered.mutate(leg=leg)

    # it works!
    mutated["year", "month", "day", "depdelay", "leg"]


@pytest.mark.parametrize("empty", [list(), dict()])
def test_projection_no_expr(table, empty):
    with pytest.raises(com.IbisTypeError, match="must select at least one"):
        table.select(empty)


# FIXME(kszucs): currently bind() flattens the list of expressions, so arbitrary
# nesting is allowed, need to revisit
# def test_projection_invalid_nested_list(table):
#     errmsg = "must be coerceable to expressions"
#     with pytest.raises(com.IbisTypeError, match=errmsg):
#         table.select(["a", ["b"]])
#     with pytest.raises(com.IbisTypeError, match=errmsg):
#         table[["a", ["b"]]]
#     with pytest.raises(com.IbisTypeError, match=errmsg):
#         table["a", ["b"]]


def test_mutate(table):
    expr = table.mutate(
        [
            (table.a + 1).name("x1"),
            table.b.sum().name("x2"),
            (_.a + 2).name("x3"),
            lambda _: (_.a + 3).name("x4"),
            ibis.literal(4),
            ibis.literal("five"),
        ],
        kw1=(table.a + 6),
        kw2=table.b.sum(),
        kw3=(_.a + 7),
        kw4=lambda _: _.a + 8,
        kw5=ibis.literal(9),
        kw6=ibis.literal("ten"),
    )
    expected = table.select(
        table,
        (table.a + 1).name("x1"),
        table.b.sum().name("x2"),
        (table.a + 2).name("x3"),
        (table.a + 3).name("x4"),
        ibis.literal(4).name("4"),
        ibis.literal("five").name("'five'"),
        (table.a + 6).name("kw1"),
        table.b.sum().name("kw2"),
        (table.a + 7).name("kw3"),
        (table.a + 8).name("kw4"),
        ibis.literal(9).name("kw5"),
        ibis.literal("ten").name("kw6"),
    )
    assert_equal(expr, expected)


def test_mutate_alter_existing_columns(table):
    new_f = table.f * 2
    foo = table.d * 2
    expr = table.mutate(f=new_f, foo=foo)

    expected = table.select(
        "a",
        "b",
        "c",
        "d",
        "e",
        new_f.name("f"),
        "g",
        "h",
        "i",
        "j",
        "k",
        foo.name("foo"),
    )

    assert_equal(expr, expected)


def test_replace_column():
    tb = api.table([("a", "int32"), ("b", "double"), ("c", "string")])

    expr = tb.b.cast("int32")
    tb2 = tb.mutate(b=expr)
    expected = tb.select(tb.a, expr.name("b"), tb.c)

    assert_equal(tb2, expected)


def test_invalid_predicate(table, schema):
    # a lookalike
    table2 = api.table(schema, name="bar")
    predicate = table2.a > 5
    with pytest.raises(IntegrityError):
        table.filter(predicate)


def test_add_predicate_coalesce(table):
    # Successive predicates get combined into one rather than nesting. This
    # is mainly to enhance readability since we could handle this during
    # expression evaluation anyway.
    pred1 = table["a"] > 5
    pred2 = table["b"] > 0

    result = simplify(table.filter(pred1).filter(pred2).op()).to_expr()
    expected = table.filter([pred1, pred2])
    assert_equal(result, expected)

    # 59, if we are not careful, we can obtain broken refs
    subset = table.filter(pred1)
    result = simplify(subset.filter([subset["b"] > 0]).op()).to_expr()
    assert_equal(result, expected)


def test_repr_same_but_distinct_objects(con):
    t = con.table("test1")
    t_copy = con.table("test1")
    table2 = t.filter(t_copy["f"] > 0)

    result = repr(table2)
    assert result.count("DatabaseTable") == 1


def test_filter_fusion_distinct_table_objects(con):
    t = con.table("test1")
    tt = con.table("test1")

    expr = t.filter(t.f > 0).filter(t.c > 0)
    expr2 = t.filter(t.f > 0).filter(tt.c > 0)
    expr3 = t.filter(tt.f > 0).filter(tt.c > 0)
    expr4 = t.filter(tt.f > 0).filter(t.c > 0)

    assert_equal(expr, expr2)
    assert repr(expr) == repr(expr2)
    assert_equal(expr, expr3)
    assert_equal(expr, expr4)


def test_rename():
    table = api.table({"x": "int32", "y": "string", "z": "double"})
    sol = sch.schema({"x_1": "int32", "y_1": "string", "z": "double"})

    # Using kwargs
    res = table.rename(x_1="x", y_1="y").schema()
    assert_equal(res, sol)

    # Using a mapping
    res = table.rename({"x_1": "x", "y_1": "y"}).schema()
    assert_equal(res, sol)

    # Using a mix
    res = table.rename({"x_1": "x"}, y_1="y").schema()
    assert_equal(res, sol)


def test_rename_duplicate_new_names():
    t = ibis.table([("a", "int64")])
    with pytest.raises(ValueError, match="for renaming 'a'"):
        t.rename({"x": "a", "y": "a"})


def test_rename_function():
    table = api.table({"x": "int32", "y": "string", "z": "double"})

    res = table.rename(lambda x: None if x == "z" else f"{x}_1").schema()
    sol = sch.schema({"x_1": "int32", "y_1": "string", "z": "double"})
    assert_equal(res, sol)

    # Explicit rename takes precedence
    res = table.rename(lambda x: f"{x}_1", z_2="z").schema()
    sol = sch.schema({"x_1": "int32", "y_1": "string", "z_2": "double"})
    assert_equal(res, sol)


def test_rename_format_string():
    t = ibis.table({"x": "int", "y": "int", "z": "int"})

    res = t.rename("_{name}_")
    sol = t.rename({"_x_": "x", "_y_": "y", "_z_": "z"})
    assert_equal(res, sol)

    with pytest.raises(ValueError, match="Format strings must"):
        t.rename("no format string parameter")

    with pytest.raises(ValueError, match="Format strings must"):
        t.rename("{unknown} format string parameter")


def test_rename_snake_case():
    cases = [
        ("cola", "cola"),
        ("col_b", "ColB"),
        ("col_c", "colC"),
        ("col_d", "col-d"),
        ("col_e", "col_e"),
        ("column_f", " Column F "),
        ("column_g_with_hyphens", "Column G-with-hyphens"),
        ("col_h_notcamelcase", "Col H notCamelCase"),
    ]
    t = ibis.table({c: "int" for _, c in cases})
    res = t.rename("snake_case")
    sol = t.rename(dict(cases))
    assert_equal(res, sol)


def test_rename_all_caps():
    cases = [
        ("COLA", "cola"),
        ("COL_B", "ColB"),
        ("COL_C", "colC"),
        ("COL_D", "col-d"),
        ("COL_E", "col_e"),
        ("COLUMN_F", " Column F "),
        ("COLUMN_G_WITH_HYPHENS", "Column G-with-hyphens"),
        ("COL_H_NOTCAMELCASE", "Col H notCamelCase"),
    ]
    t = ibis.table({c: "int" for _, c in cases})
    res = t.rename("ALL_CAPS")
    sol = t.rename(dict(cases))
    assert_equal(res, sol)


def test_limit(table):
    limited = table.limit(10, offset=5)
    assert limited.op().n == 10
    assert limited.op().offset == 5


def test_order_by(table):
    result = table.order_by(["f"]).op()

    sort_key = result.keys[0]

    assert_equal(sort_key.arg, table.f.op())
    assert sort_key.ascending

    # non-list input. per #150
    result2 = table.order_by("f").op()
    assert_equal(result, result2)

    key2 = result2.keys[0]
    assert key2.descending is False


def test_order_by_desc_deferred_sort_key(table):
    result = table.group_by("g").size().order_by(ibis._[1].desc())

    tmp = table.group_by("g").size()
    expected = tmp.order_by(ibis.desc(tmp[1]))

    assert_equal(result, expected)


def test_order_by_asc_deferred_sort_key(table):
    result = table.group_by("g").size().order_by(ibis._[1])

    tmp = table.group_by("g").size()
    expected = tmp.order_by(tmp[1])
    expected2 = tmp.order_by(ibis.asc(tmp[1]))

    assert_equal(result, expected)
    assert_equal(result, expected2)


# different instantiations create unique objects
rand = ibis.random()


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        param(ibis.null(), ibis.null().op(), id="na"),
        param(rand, rand.op(), id="random"),
        param(1.0, ibis.literal(1.0).op(), id="float"),
        param(ibis.literal("a"), ibis.literal("a").op(), id="string"),
        param(ibis.literal([1, 2, 3]), ibis.literal([1, 2, 3]).op(), id="array"),
    ],
)
def test_order_by_scalar(table, key, expected):
    result = table.order_by(key)
    assert result.op().keys == (ops.SortKey(expected),)


@pytest.mark.parametrize(
    ("key", "exc_type"),
    [
        ("bogus", com.IbisTypeError),
        (("bogus", False), com.IbisTypeError),
        (ibis.desc("bogus"), com.IbisTypeError),
        (_.bogus, AttributeError),
        (_.bogus.desc(), AttributeError),
    ],
)
@pytest.mark.parametrize(
    "expr_func",
    [
        param(lambda t: t, id="table"),
        param(lambda t: t.select("a", "b"), id="selection"),
        param(lambda t: t.group_by("a").agg(new=_.b.sum()), id="aggregation"),
    ],
)
def test_order_by_nonexistent_column_errors(table, expr_func, key, exc_type):
    # `order_by` is implemented on a few different operations, we check them
    # all in turn here.
    expr = expr_func(table)
    with pytest.raises(exc_type):
        expr.order_by(key)


@pytest.mark.parametrize(
    "method, op_cls", [("count", ops.CountStar), ("nunique", ops.CountDistinctStar)]
)
def test_table_count_nunique(table, method, op_cls):
    def f(t, **kwargs):
        return getattr(t, method)(**kwargs)

    result = f(table)
    assert isinstance(result, ir.IntegerScalar)
    assert isinstance(result.op(), op_cls)
    assert result.op().where is None

    r1 = f(table, where=table.h)
    r2 = f(table, where="h")
    r3 = f(table, where=_.h)
    r4 = f(table, where=lambda t: t.h)
    assert r1.equals(r2)
    assert r1.equals(r3)
    assert r1.equals(r4)
    assert r1.op().where.equals(table.h.op())


def test_len_raises_expression_error(table):
    with pytest.raises(com.ExpressionError):
        len(table)


def test_sum_expr_basics(table, int_col):
    # Impala gives bigint for all integer types
    result = table[int_col].sum()
    assert isinstance(result, ir.IntegerScalar)
    assert isinstance(result.op(), ops.Sum)


def test_sum_expr_basics_floats(table, float_col):
    # Impala gives double for all floating point types
    result = table[float_col].sum()
    assert isinstance(result, ir.FloatingScalar)
    assert isinstance(result.op(), ops.Sum)


def test_mean_expr_basics(table, numeric_col):
    result = table[numeric_col].mean()
    assert isinstance(result, ir.FloatingScalar)
    assert isinstance(result.op(), ops.Mean)


def test_aggregate_no_keys(table):
    metrics = [
        table["a"].sum().name("sum(a)"),
        table["c"].mean().name("mean(c)"),
    ]

    # A Table, which in SQL at least will yield a table with a single
    # row
    result = table.aggregate(metrics)
    assert isinstance(result, Table)


def test_aggregate_keys_basic(table):
    metrics = [
        table["a"].sum().name("sum(a)"),
        table["c"].mean().name("mean(c)"),
    ]

    # A Table, which in SQL at least will yield a table with a single
    # row
    result = table.aggregate(metrics, by=["g"])
    assert isinstance(result, Table)

    # it works!
    repr(result)


def test_aggregate_having_implicit_metric(table):
    metric = table.f.sum().name("total")
    by = "g"
    having = table.c.sum() > 10

    implicit_having_metric = table.aggregate(metric, by=by, having=having)
    expected_aggregate = ops.Aggregate(
        parent=table,
        groups={"g": table.g},
        metrics={"total": table.f.sum(), table.c.sum().get_name(): table.c.sum()},
    )
    expected_filter = ops.Filter(
        parent=expected_aggregate,
        predicates=[
            ops.Greater(ops.Field(expected_aggregate, table.c.sum().get_name()), 10)
        ],
    )
    expected_project = ops.Project(
        parent=expected_filter,
        values={
            "g": ops.Field(expected_filter, "g"),
            "total": ops.Field(expected_filter, "total"),
        },
    )
    assert implicit_having_metric.op() == expected_project


def test_agg_having_explicit_metric(table):
    metric = table.f.sum().name("total")
    by = "g"
    having = table.c.sum() > 10

    explicit_having_metric = table.aggregate(
        [metric, table.c.sum().name("sum")], by=by, having=having
    )
    expected_aggregate = ops.Aggregate(
        parent=table,
        groups={"g": table.g},
        metrics={"total": table.f.sum(), "sum": table.c.sum()},
    )
    expected_filter = ops.Filter(
        parent=expected_aggregate,
        predicates=[ops.Greater(ops.Field(expected_aggregate, "sum"), 10)],
    )
    assert explicit_having_metric.op() == expected_filter


def test_aggregate_keywords(table):
    t = table

    expr = t.aggregate(foo=t.f.sum(), bar=lambda x: x.f.mean(), by="g")
    expr2 = t.group_by("g").aggregate(foo=t.f.sum(), bar=lambda x: x.f.mean())
    expected = t.aggregate([t.f.sum().name("foo"), t.f.mean().name("bar")], by="g")

    assert_equal(expr, expected)
    assert_equal(expr2, expected)


def test_select_on_literals(table):
    # literal ints and strings are column indices, everything else is a value
    expr1 = table.select(col1=True, col2=1, col3="a")
    expr2 = table.select(col1=ibis.literal(True), col2=ibis.literal(1), col3=table.a)
    assert expr1.equals(expr2)


def test_filter_on_literal_boolean(table):
    expr1 = table.filter(True)
    expr2 = table.filter(ibis.literal(True))
    assert expr1.equals(expr2)


def test_filter_on_literal_string_is_column(table):
    expr1 = table.filter("h")
    expr2 = table.filter(table.h)
    assert expr1.equals(expr2)


def test_filter_on_literal_then_aggregate(table):
    # Mostly just a smoketest, this used to error on construction
    expr = table.filter(ibis.literal(True)).agg(lambda t: t.a.sum().name("total"))
    assert expr.columns == ("total",)


def test_group_by_having_api(table):
    # #154, add a HAVING post-predicate in a composable way
    metric = table.f.sum().name("foo")
    postp = table.d.mean() > 1
    expr = table.group_by("g").having(postp).aggregate(metric)

    agg = ops.Aggregate(
        parent=table,
        groups={"g": table.g},
        metrics={"foo": table.f.sum(), "Mean(d)": table.d.mean()},
    ).to_expr()
    filt = ops.Filter(
        parent=agg,
        predicates=[agg["Mean(d)"] > 1],
    ).to_expr()
    proj = ops.Project(
        parent=filt,
        values={"g": filt.g, "foo": filt.foo},
    )
    assert expr.op() == proj


def test_group_by_kwargs(table):
    t = table
    expr = t.group_by(["f", t.h], z="g", z2=t.d).aggregate(t.d.mean().name("foo"))
    expected = t.group_by(["f", t.h, t.g.name("z"), t.d.name("z2")]).aggregate(
        t.d.mean().name("foo")
    )
    assert_equal(expr, expected)


def test_group_by_nargs(table):
    t = table
    by = ["f", t.h]
    e1 = t.group_by(by, z="g").aggregate(t.d.mean().name("foo"))
    e2 = t.group_by(*by, z="g").aggregate(t.d.mean().name("foo"))
    assert_equal(e1, e2)


def test_compound_aggregate_expr(table):
    # See ibis #24
    compound_expr = (table["a"].sum() / table["a"].mean()).name("foo")

    # Validates internally
    table.aggregate([compound_expr])


def test_groupby_convenience(table):
    metrics = [table.f.sum().name("total")]

    expr = table.group_by("g").aggregate(metrics)
    expected = table.aggregate(metrics, by=["g"])
    assert_equal(expr, expected)

    group_expr = table.g.cast("double").name("g")
    expr = table.group_by(group_expr).aggregate(metrics)
    expected = table.aggregate(metrics, by=[group_expr])
    assert_equal(expr, expected)


@pytest.mark.parametrize(
    "group",
    [[], (), None, s.startswith("over9000")],
    ids=["list", "tuple", "none", "selector"],
)
def test_group_by_nothing(table, group):
    with pytest.raises(ValidationError):
        table.group_by(group)


def test_group_by_count_size(table):
    # #148, convenience for interactive use, and so forth
    result1 = table.group_by("g").size()
    result2 = table.group_by("g").count()

    expected = table.group_by("g").aggregate(table.count())

    assert_equal(result1, expected)
    assert_equal(result2, expected)


def test_group_by_column_select_api(table):
    grouped = table.group_by("g")

    result = grouped.f.sum()
    expected = grouped.aggregate(table.f.sum().name("sum(f)"))
    assert_equal(result, expected)

    supported_functions = ["sum", "mean", "count", "size", "max", "min"]

    # make sure they all work
    for fn in supported_functions:
        getattr(grouped.f, fn)()


def test_value_counts(table):
    expr1 = table.g.value_counts()
    expr2 = table.select("g").group_by("g").aggregate(g_count=_.count())
    assert expr1.columns == ("g", "g_count")
    assert_equal(expr1, expr2)

    expr3 = table.g.value_counts(name="freq")
    expr4 = table.select("g").group_by("g").aggregate(freq=_.count())
    assert expr3.columns == ("g", "freq")
    assert_equal(expr3, expr4)


def test_value_counts_on_window_function(table):
    expr = (table.a - table.a.mean()).name("x").value_counts(name="count")
    assert expr.columns == ("x", "count")


def test_value_counts_unnamed_expr(con):
    nation = con.table("tpch_nation")

    expr = nation.n_name.lower().value_counts()
    expected = nation.n_name.lower().name("Lowercase(n_name)").value_counts()
    assert_equal(expr, expected)


def test_aggregate_unnamed_expr(con):
    nation = con.table("tpch_nation")
    expr = nation.n_name.lower().left(1)

    agg = nation.group_by(expr).aggregate(nation.count().name("metric"))
    schema = agg.schema()
    assert schema.names == ("Substring(Lowercase(n_name), 0, 1)", "metric")
    assert schema.types == (dt.string, dt.int64)


def test_join_no_predicate_list(con):
    region = con.table("tpch_region")
    nation = con.table("tpch_nation")

    pred = region.r_regionkey == nation.n_regionkey
    joined = region.inner_join(nation, pred)

    with join_tables(joined) as (r1, r2):
        expected = ops.JoinChain(
            first=r1,
            rest=[ops.JoinLink("inner", r2, [r1.r_regionkey == r2.n_regionkey])],
            values={
                "r_regionkey": r1.r_regionkey,
                "r_name": r1.r_name,
                "r_comment": r1.r_comment,
                "n_nationkey": r2.n_nationkey,
                "n_name": r2.n_name,
                "n_regionkey": r2.n_regionkey,
                "n_comment": r2.n_comment,
            },
        )
        assert joined.op() == expected


def test_join_deferred(con):
    region = con.table("tpch_region")
    nation = con.table("tpch_nation")

    res = region.join(nation, _.r_regionkey == nation.n_regionkey)

    with join_tables(res) as (r1, r2):
        expected = ops.JoinChain(
            first=r1,
            rest=[ops.JoinLink("inner", r2, [r1.r_regionkey == r2.n_regionkey])],
            values={
                "r_regionkey": r1.r_regionkey,
                "r_name": r1.r_name,
                "r_comment": r1.r_comment,
                "n_nationkey": r2.n_nationkey,
                "n_name": r2.n_name,
                "n_regionkey": r2.n_regionkey,
                "n_comment": r2.n_comment,
            },
        )
        assert res.op() == expected


def test_join_invalid_predicate(con):
    region = con.table("tpch_region")
    nation = con.table("tpch_nation")

    with pytest.raises(com.InputTypeError):
        region.inner_join(nation, object())


def test_asof_join():
    left = ibis.table([("time", "int32"), ("value", "double")])
    right = ibis.table([("time", "int32"), ("value2", "double")])
    joined = api.asof_join(left, right, "time")

    assert joined.columns == ("time", "value", "time_right", "value2")
    pred = joined.op().rest[0].predicates[0]
    assert pred.left.name == pred.right.name == "time"


# TODO(kszucs): ensure the correctness of the pd.merge_asof(by=...) argument emulation
def test_asof_join_with_by():
    left = ibis.table([("time", "int32"), ("key", "int32"), ("value", "double")])
    right = ibis.table([("time", "int32"), ("key", "int32"), ("value2", "double")])

    join_without_by = api.asof_join(left, right, "time")
    with join_tables(join_without_by) as (r1, r2):
        r2 = join_without_by.op().rest[0].table.to_expr()
        expected = ops.JoinChain(
            first=r1,
            rest=[ops.JoinLink("asof", r2, [r1.time >= r2.time])],
            values={
                "time": r1.time,
                "key": r1.key,
                "value": r1.value,
                "time_right": r2.time,
                "key_right": r2.key,
                "value2": r2.value2,
            },
        )
        assert join_without_by.op() == expected

    join_with_predicates = api.asof_join(left, right, "time", "key")
    with join_tables(join_with_predicates) as (r1, r2):
        expected = ops.JoinChain(
            first=r1,
            rest=[
                ops.JoinLink("asof", r2, [r1.time >= r2.time, r1.key == r2.key]),
            ],
            values={
                "time": r1.time,
                "key": r1.key,
                "value": r1.value,
                "time_right": r2.time,
                "key_right": r2.key,
                "value2": r2.value2,
            },
        )
        assert join_with_predicates.op() == expected


@pytest.mark.parametrize(
    ("ibis_interval", "timedelta_interval"),
    [
        (ibis.interval(days=2), "2 days"),
        (ibis.interval(hours=5), "5 hours"),
        (ibis.interval(minutes=7), "7 minutes"),
        (ibis.interval(seconds=9), "9 seconds"),
        (ibis.interval(milliseconds=11), "11 milliseconds"),
        (ibis.interval(microseconds=15), "15 microseconds"),
        (ibis.interval(nanoseconds=17), "17 nanoseconds"),
    ],
)
def test_asof_join_with_tolerance(ibis_interval, timedelta_interval):
    pd = pytest.importorskip("pandas")

    left = ibis.table([("time", "timestamp"), ("key", "int32"), ("value", "double")])
    right = ibis.table([("time", "timestamp"), ("key", "int32"), ("value2", "double")])

    for interval in [ibis_interval, pd.Timedelta(timedelta_interval)] + [
        pd.Timedelta(timedelta_interval).to_pytimedelta()
    ] * ("nanoseconds" not in timedelta_interval):
        joined = api.asof_join(left, right, "time", tolerance=interval)

        asof = left.asof_join(right, "time")
        filt = asof.filter(
            asof.time <= asof.time_right + interval,
            asof.time >= asof.time_right - interval,
        )
        join = left.left_join(filt, [left.time == filt.time])
        expected = join.select(
            left,
            time_right=filt.time_right,
            key_right=filt.key_right,
            value2=filt.value2,
        )

        assert joined.equals(expected)


def test_equijoin_schema_merge():
    table1 = ibis.table([("key1", "string"), ("value1", "double")])
    table2 = ibis.table([("key2", "string"), ("stuff", "int32")])

    pred = table1["key1"] == table2["key2"]
    join_types = ["inner_join", "left_join", "outer_join"]

    ex_schema = ibis.schema(
        names=["key1", "value1", "key2", "stuff"],
        types=["string", "double", "string", "int32"],
    )

    for fname in join_types:
        f = getattr(table1, fname)
        joined = f(table2, [pred])
        assert_equal(joined.schema(), ex_schema)


def test_join_combo_with_projection(table):
    # Test a case where there is column name overlap, but the projection
    # passed makes it a non-issue. Highly relevant with self-joins
    #
    # For example, where left/right have some field names in common:
    # SELECT left.*, right.a, right.b
    # FROM left join right on left.key = right.key
    t = table
    t2 = t.mutate(foo=t.f * 2, bar=t.f * 4)

    # this works
    joined = t.left_join(t2, [t["g"] == t2["g"]])
    proj = joined.select([t, t2["foo"], t2["bar"]])
    repr(proj)


def test_self_join(table):
    # Self-joins are problematic with this design because column
    # expressions may reference either the left or right  For example:
    #
    # SELECT left.key, sum(left.value - right.value) as total_deltas
    # FROM table left
    #  INNER JOIN table right
    #    ON left.current_period = right.previous_period + 1
    # GROUP BY 1
    #
    # One way around the self-join issue is to force the user to add
    # prefixes to the joined fields, then project using those. Not that
    # satisfying, though.
    left = table
    right = table.view()
    metric = (left["a"] - right["b"]).mean().name("metric")

    joined = left.inner_join(right, [right["g"] == left["g"]])

    # Project out left table schema
    proj = joined.select(left)
    assert_equal(proj.schema(), left.schema())

    # Try aggregating on top of joined
    aggregated = joined.aggregate([metric], by=[left["g"]])
    ex_schema = api.Schema({"g": "string", "metric": "double"})
    assert_equal(aggregated.schema(), ex_schema)


def test_self_join_no_view_convenience(table):
    # #165, self joins ought to be possible when the user specifies the
    # column names to join on rather than referentially-valid expressions

    result = table.join(table, [("g", "g")])
    expected_cols = table.columns
    # TODO(kszucs): the inner join convenience to don't duplicate the
    # equivalent columns from the right table is not implemented yet
    expected_cols += tuple(f"{c}_right" for c in table.columns if c != "g")
    assert result.columns == expected_cols


def test_join_project_after():
    # e.g.
    #
    # SELECT L.foo, L.bar, R.baz, R.qux
    # FROM table1 L
    #   INNER JOIN table2 R
    #     ON L.key = R.key
    #
    # or
    #
    # SELECT L.*, R.baz
    # ...
    #
    # The default for a join is selecting all fields if possible
    table1 = ibis.table([("key1", "string"), ("value1", "double")])
    table2 = ibis.table([("key2", "string"), ("stuff", "int32")])

    pred = table1["key1"] == table2["key2"]

    joined = table1.left_join(table2, [pred])
    projected = joined.select([table1, table2["stuff"]])
    assert projected.schema().names == ("key1", "value1", "stuff")

    projected = joined.select([table2, table1["key1"]])
    assert projected.schema().names == ("key2", "stuff", "key1")


def test_semi_join_schema():
    # A left semi join discards the schema of the right table
    table1 = ibis.table([("key1", "string"), ("value1", "double")])
    table2 = ibis.table([("key2", "string"), ("stuff", "double")])

    pred = table1["key1"] == table2["key2"]
    semi_joined = table1.semi_join(table2, [pred])

    result_schema = semi_joined.schema()
    assert_equal(result_schema, table1.schema())


def test_cross_join(table):
    metrics = [
        table["a"].sum().name("sum_a"),
        table["b"].mean().name("mean_b"),
    ]
    scalar_aggs = table.aggregate(metrics)

    joined = table.cross_join(scalar_aggs)
    agg_schema = api.Schema({"sum_a": "int64", "mean_b": "double"})
    ex_schema = table.schema() | agg_schema
    assert_equal(joined.schema(), ex_schema)


def test_cross_join_multiple(table):
    a = table.select("a", "b", "c")
    b = table.select("d", "e")
    c = table.select("f", "h")

    joined = ibis.cross_join(a, b, c)
    with join_tables(joined) as (r1, r2, r3):
        expected = ops.JoinChain(
            first=r1,
            rest=[
                ops.JoinLink("cross", r2, []),
                ops.JoinLink("cross", r3, []),
            ],
            values={
                "a": r1.a,
                "b": r1.b,
                "c": r1.c,
                "d": r2.d,
                "e": r2.e,
                "f": r3.f,
                "h": r3.h,
            },
        )
        assert joined.op() == expected
        # TODO(kszucs): it must be simplified first using an appropriate rewrite rule
        assert not joined.equals(a.cross_join(b.cross_join(c)))


def test_filter_join():
    table1 = ibis.table({"key1": "string", "key2": "string", "value1": "double"})
    table2 = ibis.table({"key3": "string", "value2": "double"})

    # It works!
    joined = table1.inner_join(table2, [table1["key1"] == table2["key3"]])
    filtered = joined.filter([table1.value1 > 0])
    repr(filtered)


def test_inner_join_overlapping_column_names():
    t1 = ibis.table([("foo", "string"), ("bar", "string"), ("value1", "double")])
    t2 = ibis.table([("foo", "string"), ("bar", "string"), ("value2", "double")])

    joined = t1.join(t2, "foo")
    expected = t1.join(t2, t1.foo == t2.foo)
    assert_equal(joined, expected)
    assert joined.columns == ("foo", "bar", "value1", "bar_right", "value2")

    joined = t1.join(t2, ["foo", "bar"])
    expected = t1.join(t2, [t1.foo == t2.foo, t1.bar == t2.bar])
    assert_equal(joined, expected)
    assert joined.columns == ("foo", "bar", "value1", "value2")

    # Equality predicates don't have same name, need to rename
    joined = t1.join(t2, t1.foo == t2.bar)
    assert joined.columns == (
        "foo",
        "bar",
        "value1",
        "foo_right",
        "bar_right",
        "value2",
    )

    # Not all predicates are equality, still need to rename
    joined = t1.join(t2, ["foo", t1.value1 < t2.value2])
    assert joined.columns == (
        "foo",
        "bar",
        "value1",
        "foo_right",
        "bar_right",
        "value2",
    )


@pytest.mark.parametrize(
    "key_maker",
    [
        lambda t1, t2: t1.foo_id == t2.foo_id,
        lambda *__: [("foo_id", "foo_id")],
        lambda t1, t2: [(t1.foo_id, t2.foo_id)],
        lambda *__: [(_.foo_id, _.foo_id)],
        lambda t1, __: [(t1.foo_id, _.foo_id)],
        lambda t1, t2: [(t1[2], t2[0])],  # foo_id is 2nd in t1, 0th in t2
        lambda *_: [(lambda t: t.foo_id, lambda t: t.foo_id)],
    ],
)
def test_join_key_alternatives(con, key_maker):
    t1 = con.table("star1")
    t2 = con.table("star2")
    key = key_maker(t1, t2)

    joined = t1.inner_join(t2, key)
    with join_tables(joined) as (r1, r2):
        expected = ops.JoinChain(
            first=r1,
            rest=[
                ops.JoinLink("inner", r2, [r1.foo_id == r2.foo_id]),
            ],
            values={
                "c": r1.c,
                "f": r1.f,
                "foo_id": r1.foo_id,
                "bar_id": r1.bar_id,
                "value1": r2.value1,
                "value3": r2.value3,
            },
        )
        assert joined.op() == expected


def test_join_key_invalid(con):
    t1 = con.table("star1")
    t2 = con.table("star2")

    with pytest.raises(ExpressionError):
        t1.inner_join(t2, [("foo_id", "foo_id", "foo_id")])

    # it is working now
    t1.inner_join(t2, [(s.cols("foo_id"), s.cols("foo_id"))])


def test_join_invalid_refs(con):
    t1 = con.table("star1")
    t2 = con.table("star2")
    t3 = con.table("star3")

    predicate = t1.bar_id == t3.bar_id
    with pytest.raises(com.IntegrityError):
        t1.inner_join(t2, [predicate])


def test_join_invalid_expr_type(con):
    left = con.table("star1")
    invalid_right = left.foo_id
    join_key = ["bar_id"]

    with pytest.raises(com.IbisTypeError):
        left.inner_join(invalid_right, join_key)


def test_join_non_boolean_expr(con):
    t1 = con.table("star1")
    t2 = con.table("star2")

    # oops
    predicate = t1.f * t2.value1
    with pytest.raises(ValidationError):
        t1.inner_join(t2, [predicate])


def test_unravel_compound_equijoin():
    t1 = ibis.table(
        [
            ("key1", "string"),
            ("key2", "string"),
            ("key3", "string"),
            ("value1", "double"),
        ],
        "foo_table",
    )

    t2 = ibis.table(
        [
            ("key1", "string"),
            ("key2", "string"),
            ("key3", "string"),
            ("value2", "double"),
        ],
        "bar_table",
    )

    p1 = t1.key1 == t2.key1
    p2 = t1.key2 == t2.key2
    p3 = t1.key3 == t2.key3

    joined = t1.inner_join(t2, [p1 & p2 & p3])
    with join_tables(joined) as (r1, r2):
        expected = ops.JoinChain(
            first=r1,
            rest=[
                ops.JoinLink(
                    "inner",
                    r2,
                    [r1.key1 == r2.key1, r1.key2 == r2.key2, r1.key3 == r2.key3],
                )
            ],
            values={
                "key1": r1.key1,
                "key2": r1.key2,
                "key3": r1.key3,
                "value1": r1.value1,
                "value2": r2.value2,
            },
        )
        assert joined.op() == expected


def test_union(
    setops_table_foo,
    setops_table_bar,
    setops_table_baz,
    setops_relation_error_message,
):
    result = setops_table_foo.union(setops_table_bar)
    assert isinstance(result.op(), ops.Union)
    assert not result.op().distinct

    result = setops_table_foo.union(setops_table_bar, distinct=True)
    assert result.op().distinct

    with pytest.raises(RelationError, match=setops_relation_error_message):
        setops_table_foo.union(setops_table_baz)


def test_intersection(
    setops_table_foo,
    setops_table_bar,
    setops_table_baz,
    setops_relation_error_message,
):
    result = setops_table_foo.intersect(setops_table_bar)
    assert isinstance(result.op(), ops.Intersection)

    with pytest.raises(RelationError, match=setops_relation_error_message):
        setops_table_foo.intersect(setops_table_baz)


def test_difference(
    setops_table_foo,
    setops_table_bar,
    setops_table_baz,
    setops_relation_error_message,
):
    result = setops_table_foo.difference(setops_table_bar)
    assert isinstance(result.op(), ops.Difference)

    with pytest.raises(RelationError, match=setops_relation_error_message):
        setops_table_foo.difference(setops_table_baz)


def test_column_ref_on_projection_rename(con):
    region = con.table("tpch_region")
    nation = con.table("tpch_nation")
    customer = con.table("tpch_customer")

    joined = region.inner_join(
        nation, [region.r_regionkey == nation.n_regionkey]
    ).inner_join(customer, [customer.c_nationkey == nation.n_nationkey])

    proj_exprs = [
        customer,
        nation.n_name.name("nation"),
        region.r_name.name("region"),
    ]
    joined = joined.select(proj_exprs)

    metrics = [joined.c_acctbal.sum().name("metric")]

    # it works!
    joined.aggregate(metrics, by=["region"])


@pytest.fixture
def t1():
    return ibis.table(
        [("key1", "string"), ("key2", "string"), ("value1", "double")], "foo"
    )


@pytest.fixture
def t2():
    return ibis.table([("key1", "string"), ("key2", "string")], "bar")


def test_unresolved_existence_predicate(t1, t2):
    expr = (t1.key1 == t2.key1).any()
    assert isinstance(expr, Deferred)

    filtered = t2.filter(t1.key1 == t2.key1)
    subquery = ops.ExistsSubquery(filtered)
    expected = ops.Filter(parent=t1, predicates=[subquery])
    assert t1.filter(expr).op() == expected

    filtered = t1.filter(t1.key1 == t2.key1)
    subquery = ops.ExistsSubquery(filtered)
    expected = ops.Filter(parent=t2, predicates=[subquery])
    assert t2.filter(expr).op() == expected


def test_aggregate_metrics(table):
    functions = [
        lambda x: x.e.sum().name("esum"),
        lambda x: x.f.sum().name("fsum"),
    ]
    exprs = [table.e.sum().name("esum"), table.f.sum().name("fsum")]

    result = table.aggregate(functions[0])
    expected = table.aggregate(exprs[0])
    assert_equal(result, expected)

    result = table.aggregate(functions)
    expected = table.aggregate(exprs)
    assert_equal(result, expected)


def test_group_by_keys(table):
    m = table.mutate(foo=table.f * 2, bar=table.e / 2)

    expr = m.group_by(lambda x: x.foo).size()
    expected = m.group_by("foo").size()
    assert_equal(expr, expected)

    expr = m.group_by([lambda x: x.foo, lambda x: x.bar]).size()
    expected = m.group_by(["foo", "bar"]).size()
    assert_equal(expr, expected)


def test_having(table):
    m = table.mutate(foo=table.f * 2, bar=table.e / 2)
    expr = m.group_by("foo").having(lambda x: x.foo.sum() > 10).size()

    agg = ops.Aggregate(
        parent=m,
        groups={"foo": m.foo},
        metrics={"CountStar()": ops.CountStar(m), "Sum(foo)": ops.Sum(m.foo)},
    ).to_expr()
    filt = ops.Filter(
        parent=agg,
        predicates=[agg["Sum(foo)"] > 10],
    ).to_expr()
    proj = ops.Project(
        parent=filt,
        values={"foo": filt.foo, "CountStar()": filt["CountStar()"]},
    ).to_expr()

    assert expr.equals(proj)


def test_filter(table):
    m = table.mutate(foo=table.f * 2, bar=table.e / 2)

    result = m.filter(lambda x: x.foo > 10)
    expected = m.filter(m.foo > 10)
    assert_equal(result, expected)

    result = m.filter([lambda x: x.foo > 10, lambda x: x.bar < 0])
    expected = m.filter([m.foo > 10, m.bar < 0])
    assert_equal(result, expected)


def test_order_by2(table):
    m = table.mutate(foo=table.e + table.f)

    result = m.order_by(lambda x: -x.foo)
    expected = m.order_by(-m.foo)
    assert_equal(result, expected)

    result = m.order_by(lambda x: ibis.desc(x.foo))
    expected = m.order_by(ibis.desc("foo"))
    assert_equal(result, expected)

    result = m.order_by(ibis.desc(lambda x: x.foo))
    expected = m.order_by(ibis.desc("foo"))
    assert_equal(result, expected)

    result = m.order_by(ibis.asc(lambda x: x.foo))
    expected = m.order_by("foo")
    assert_equal(result, expected)


def test_projection2(table):
    m = table.mutate(foo=table.f * 2)

    def f(x):
        return (x.foo * 2).name("bar")

    result = m.select([f, "f"])
    expected = m.select([f(m), "f"])
    assert_equal(result, expected)


def test_mutate2(table):
    m = table.mutate(foo=table.f * 2)

    def g(x):
        return x.foo * 2

    def h(x):
        return x.bar * 2

    result = m.mutate(bar=g).mutate(baz=h)

    m2 = m.mutate(bar=g(m))
    expected = m2.mutate(baz=h(m2))

    assert_equal(result, expected)


def test_groupby_mutate(table):
    t = table

    g = t.group_by("g").order_by("f")
    expr = g.mutate(foo=lambda x: x.f.lag(), bar=lambda x: x.f.rank())
    expected = g.mutate(foo=t.f.lag(), bar=t.f.rank())

    assert_equal(expr, expected)


def test_groupby_projection(table):
    t = table

    g = t.group_by("g").order_by("f")
    expr = g.select([lambda x: x.f.lag().name("foo"), lambda x: x.f.rank().name("bar")])
    expected = g.select([t.f.lag().name("foo"), t.f.rank().name("bar")])

    assert_equal(expr, expected)


def test_pickle_table_expr():
    schema = [("time", "timestamp"), ("key", "string"), ("value", "double")]
    t0 = ibis.table(schema, name="t0")
    raw = pickle.dumps(t0, protocol=2)
    t1 = pickle.loads(raw)
    assert t1.equals(t0)


def test_pickle_table_node(table):
    n0 = table.op()
    assert_pickle_roundtrip(n0)


def test_pickle_projection_node(table):
    m = table.mutate(foo=table.f * 2)

    def f(x):
        return (x.foo * 2).name("bar")

    node = m.select([f, "f"]).op()

    assert_pickle_roundtrip(node)


def test_pickle_group_by(table):
    m = table.mutate(foo=table.f * 2, bar=table.e / 2)
    expr = m.group_by(lambda x: x.foo).size()
    node = expr.op()

    assert_pickle_roundtrip(node)


def test_pickle_asof_join():
    left = ibis.table([("time", "int32"), ("value", "double")])
    right = ibis.table([("time", "int32"), ("value2", "double")])
    joined = api.asof_join(left, right, "time")
    node = joined.op()

    assert_pickle_roundtrip(node)


def test_group_by_key_function():
    t = ibis.table([("a", "timestamp"), ("b", "string"), ("c", "double")])
    expr = t.group_by(new_key=lambda t: t.b.length()).aggregate(foo=t.c.mean())
    assert expr.columns == ("new_key", "foo")


def test_unbound_table_name():
    t = ibis.table([("a", "timestamp")])
    name = t.op().name
    match = re.match(r"^unbound_table_\d+$", name)
    assert match is not None


class MyTable:
    a: int
    b: str
    c: list[float]


def test_unbound_table_using_class_definition():
    expected_schema = ibis.schema({"a": "int64", "b": "string", "c": "array<double>"})

    t1 = ibis.table(MyTable)
    t2 = ibis.table(MyTable, name="MyNamedTable")

    cases = {t1: "MyTable", t2: "MyNamedTable"}
    for t, name in cases.items():
        assert isinstance(t, ir.Table)
        assert isinstance(t.op(), ops.UnboundTable)
        assert t.schema() == expected_schema
        assert t.get_name() == name


def test_mutate_chain():
    one = ibis.table([("a", "string"), ("b", "string")], name="t")
    two = one.mutate(b=lambda t: t.b.fill_null("Short Term"))
    three = two.mutate(a=lambda t: t.a.fill_null("Short Term"))

    values = three.op().values
    assert isinstance(values["a"], ops.Coalesce)
    assert isinstance(values["b"], ops.Field)
    assert values["b"].rel == two.op()

    three_opt = simplify(three.op())
    assert three_opt == ops.Project(
        parent=one,
        values={
            "a": one.a.fill_null("Short Term"),
            "b": one.b.fill_null("Short Term"),
        },
    )


# TODO(kszucs): move this test case to ibis/tests/sql since it requires the
# sql backend to be executed
# def test_multiple_dbcon():
#     """Expr from multiple connections to same DB should be compatible."""
#     con1 = MockBackend()
#     con2 = MockBackend()

#     con1.table("alltypes").union(con2.table("alltypes")).execute()


# TODO(kszucs): move this test to ibis/tests/sql since it requires the
# sql backend to be executed
# def test_multiple_db_different_backends():
#     con1 = MockBackend()
#     con2 = MockAlchemyBackend()

#     backend1_table = con1.table("alltypes")
#     backend2_table = con2.table("alltypes")

#     expr = backend1_table.union(backend2_table)
#     with pytest.raises(com.IbisError, match="Multiple backends"):
#         expr.compile()


def test_merge_as_of_allows_overlapping_columns():
    # GH3295
    table = ibis.table(
        [
            ("field", "string"),
            ("value", "float64"),
            ("timestamp_received", "timestamp"),
        ],
        name="t",
    )

    signal_one = table.filter(
        table["field"].contains("signal_one") & table["field"].contains("current")
    )["value", "timestamp_received", "field"]
    signal_one = signal_one.rename(current="value", signal_one="field")

    signal_two = table.filter(
        table["field"].contains("signal_two") & table["field"].contains("voltage")
    )["value", "timestamp_received", "field"]
    signal_two = signal_two.rename(voltage="value", signal_two="field")

    merged = signal_one.asof_join(signal_two, "timestamp_received")
    assert merged.columns == (
        "current",
        "timestamp_received",
        "signal_one",
        "voltage",
        "timestamp_received_right",
        "signal_two",
    )


def test_select_from_unambiguous_join_with_strings():
    # GH1387
    t = ibis.table([("a", "int64"), ("b", "string")])
    s = ibis.table([("b", "int64"), ("c", "string")])
    joined = t.left_join(s, [t.b == s.c])
    expr = joined.select(t, "c")
    assert expr.columns == ("a", "b", "c")


def test_filter_applied_to_join():
    # GH2437
    countries = ibis.table([("iso_alpha3", "string")])
    gdp = ibis.table([("country_code", "string"), ("year", "int64")])

    expr = countries.inner_join(
        gdp, [countries["iso_alpha3"] == gdp["country_code"]]
    ).filter(gdp["year"] == 2017)
    assert expr.columns == ("iso_alpha3", "country_code", "year")


@pytest.mark.parametrize("how", ["inner", "left", "outer", "right"])
def test_join_lname_rname(how):
    left = ibis.table([("id", "int64"), ("first_name", "string")])
    right = ibis.table([("id", "int64"), ("last_name", "string")])
    method = getattr(left, f"{how}_join")

    expr = method(right)
    assert expr.columns == ("id", "first_name", "id_right", "last_name")

    expr = method(right, rname="right_{name}")
    assert expr.columns == ("id", "first_name", "right_id", "last_name")

    expr = method(right, lname="left_{name}", rname="")
    assert expr.columns == ("left_id", "first_name", "id", "last_name")

    expr = method(right, rname="right_{name}", lname="left_{name}")
    assert expr.columns == ("left_id", "first_name", "right_id", "last_name")

    expr = method(right, rname="{name}_z", lname="{name}_z")
    # As is, the two id columns collide with each other
    with pytest.raises(com.IntegrityError, match=r"Name collisions: {'id_z'}"):
        expr.columns  # noqa: B018
    with pytest.raises(com.IntegrityError, match=r"Name collisions: {'id_z'}"):
        expr.schema()
    with pytest.raises(com.IntegrityError, match=r"Name collisions: {'id_z'}"):
        expr.count()
    # But if we are explicit about selecting out the id columns,
    # we can avoid the collision.
    assert expr.select(left.id, "first_name").columns == ("id", "first_name")
    assert expr.select(left.id, "first_name", foo=right.id).columns == (
        "id",
        "first_name",
        "foo",
    )


def test_join_lname_rname_still_collide():
    t1 = ibis.table({"id": "int64", "col1": "int64", "col2": "int64"})
    t2 = ibis.table({"id": "int64", "col1": "int64", "col2": "int64"})
    t3 = ibis.table({"id": "int64", "col1": "int64", "col2": "int64"})

    with pytest.raises(com.IntegrityError):
        t1.left_join(t2, "id").left_join(t3, "id")._finish()

    # assert "`['col1_right', 'col2_right', 'id_right']`" in str(rec.value)
    # assert "`lname='', rname='{name}_right'`" in str(rec.value)


def test_drop():
    t = ibis.table(dict.fromkeys("abcd", "int"))

    assert t.drop() is t

    res = t.drop("a")
    assert res.schema() == t.select("b", "c", "d").schema()

    res = t.drop("a", "b")
    assert res.schema() == t.select("c", "d").schema()

    assert res.schema() == t.drop(s.matches("a|b")).schema()

    res = t.drop(_.a)
    assert res.schema() == t.select("b", "c", "d").schema()

    res = t.drop(_.a, _.b)
    assert res.schema() == t.select("c", "d").schema()

    res = t.drop(_.a, "b")
    assert res.schema() == t.select("c", "d").schema()

    with pytest.raises(com.IbisTypeError):
        t.drop("e")


def test_drop_equality():
    t = ibis.table(dict.fromkeys("abcd", "int"))

    assert t.drop("a", "b").equals(t.drop("b", "a"))


def test_python_table_ambiguous():
    with pytest.raises(NotImplementedError):
        ibis.memtable(
            [(1,)],
            schema=ibis.schema(dict(a="int8")),
            columns=["a"],
        )


@pytest.mark.parametrize("make", ["array", "chunked_array"])
def test_memtable_from_mapping_of_pyarrow(make):
    pa = pytest.importorskip("pyarrow")

    floats = [1.0, float("nan"), None]
    # not representable as a float64
    ints = [2**60 + 1, None, 3]
    if make == "array":
        data = {"f": pa.array(floats), "i": pa.array(ints)}
    else:
        data = {"f": pa.chunked_array([floats]), "i": pa.chunked_array([ints])}

    t = ibis.memtable(data)
    assert t.schema() == ibis.schema({"f": "float64", "i": "int64"})

    result = t.op().data.to_pyarrow(t.schema())
    assert result["f"].is_null().to_pylist() == [False, False, True]
    assert result["i"].to_pylist() == ints


@pytest.mark.parametrize(
    ("kwargs", "dtype"),
    [({"columns": ["b"]}, "int64"), ({"schema": {"b": "int32"}}, "int32")],
    ids=["columns", "schema"],
)
def test_memtable_from_mapping_of_pyarrow_selects_columns(kwargs, dtype):
    pa = pytest.importorskip("pyarrow")

    t = ibis.memtable({"a": pa.array([1]), "b": pa.array([2])}, **kwargs)
    assert t.schema() == ibis.schema({"b": dtype})

    result = t.op().data.to_pyarrow(t.schema())
    assert result.schema == t.schema().to_pyarrow()
    assert result.to_pydict() == {"b": [2]}


def test_memtable_from_pyarrow_table_applies_schema():
    pa = pytest.importorskip("pyarrow")

    t = ibis.memtable(pa.table({"a": [1]}), schema={"a": "int32"})

    result = t.op().data.to_pyarrow(t.schema())
    assert result.schema == t.schema().to_pyarrow()
    assert result.to_pydict() == {"a": [1]}


# These are the results that we want. Remove the marker once they are true.
through_pandas = pytest.mark.xfail(
    reason="pandas turns NaN into null, and integers next to a null into floats",
    raises=AssertionError,
)


@pytest.mark.parametrize(
    ("values", "dtype", "expected"),
    [
        param([1, 2], "int64", [1, 2], id="int"),
        param([1, None], "int64", [1, None], id="int-null", marks=through_pandas),
        # 2**60 + 1 isn't representable as a float64
        param([2**60 + 1, 1], "int64", [2**60 + 1, 1], id="big-int"),
        param(
            [2**60 + 1, None],
            "int64",
            [2**60 + 1, None],
            id="big-int-null",
            marks=through_pandas,
        ),
        param([1, 2.5], "float64", [1.0, 2.5], id="int-float"),
        param([1.5, None], "float64", [1.5, None], id="float-null"),
        param(
            [1.5, float("nan")],
            "float64",
            [1.5, float("nan")],
            id="float-nan",
            marks=through_pandas,
        ),
        param(
            [1.5, float("nan"), None],
            "float64",
            [1.5, float("nan"), None],
            id="nan-null",
            marks=through_pandas,
        ),
        param(
            [float("nan")],
            "float64",
            [float("nan")],
            id="all-nan",
            marks=through_pandas,
        ),
        param([float("inf")], "float64", [float("inf")], id="inf"),
        param([True, False], "boolean", [True, False], id="bool"),
        param([True, None], "boolean", [True, None], id="bool-null"),
        param(["a", "b"], "string", ["a", "b"], id="string"),
        param([b"a", None], "binary", [b"a", None], id="binary-null"),
        param([None, None], "null", [None, None], id="all-null"),
        param([], "float64", [], id="empty"),
        param(
            [datetime.date(2024, 1, 1), None],
            "date",
            [datetime.date(2024, 1, 1), None],
            id="date-null",
        ),
        param(
            [datetime.datetime(2024, 1, 1, 2), None],
            "timestamp",
            [datetime.datetime(2024, 1, 1, 2), None],
            id="timestamp-null",
        ),
        param(
            [decimal.Decimal("1.1"), decimal.Decimal("22.22")],
            "decimal(4, 2)",
            [decimal.Decimal("1.10"), decimal.Decimal("22.22")],
            id="decimal",
        ),
        param([[1, 2], None], "array<int64>", [[1, 2], None], id="array-null"),
        param([{"a": 1}, None], "struct<a: int64>", [{"a": 1}, None], id="struct-null"),
    ],
)
def test_memtable_from_mapping_of_lists(values, dtype, expected):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    t = ibis.memtable({"x": values})
    assert t.schema() == ibis.schema({"x": dtype})
    result = t.op().data.to_pyarrow(t.schema()).to_pydict()
    # NaN isn't equal to itself, so compare the representation
    assert repr(result) == repr({"x": expected})


@pytest.mark.parametrize(
    ("values", "dtype", "expected"),
    [
        param([1, 2], "int8", [1, 2], id="int"),
        param(
            [2**60 + 1, None],
            "int64",
            [2**60 + 1, None],
            id="big-int-null",
            marks=through_pandas,
        ),
        param([1, None], "float64", [1.0, None], id="int-to-float"),
        param(
            [1.5, float("nan"), None],
            "float64",
            [1.5, float("nan"), None],
            id="nan-null",
            marks=through_pandas,
        ),
        param([None, None], "string", [None, None], id="all-null"),
        param([], "int64", [], id="empty"),
    ],
)
def test_memtable_from_mapping_of_lists_with_schema(values, dtype, expected):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    schema = ibis.schema({"x": dtype})
    t = ibis.memtable({"x": values}, schema=schema)
    assert t.schema() == schema

    result = t.op().data.to_pyarrow(schema)
    assert result.schema == schema.to_pyarrow()
    assert repr(result.to_pydict()) == repr({"x": expected})


def test_memtable_from_mapping_of_lists_with_schema_lossy():
    pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")

    t = ibis.memtable({"x": [1.5]}, schema={"x": "int64"})
    with pytest.raises(pa.ArrowInvalid):
        t.op().data.to_pyarrow(t.schema())


@pytest.mark.parametrize(
    ("data", "columns", "expected"),
    [
        param({"a": [1, 2], "b": 3}, None, {"a": [1, 2], "b": [3, 3]}, id="scalar"),
        param(
            {"a": (1, None)}, None, {"a": [1, None]}, id="tuple", marks=through_pandas
        ),
        param({"a": range(2)}, None, {"a": [0, 1]}, id="range"),
        param({0: [1], 1: [2]}, None, {"col0": [1], "col1": [2]}, id="int-names"),
        param({"a": [1], "b": [2]}, ["b"], {"b": [2]}, id="columns"),
        param(
            [{"a": 1}, {"b": 2}],
            None,
            {"a": [1, None], "b": [None, 2]},
            id="rows",
            marks=through_pandas,
        ),
        param(
            [(1.5,), (float("nan"),)],
            ["a"],
            {"a": [1.5, float("nan")]},
            id="tuples",
            marks=through_pandas,
        ),
    ],
)
def test_memtable_from_python_data(data, columns, expected):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    t = ibis.memtable(data, columns=columns)
    result = t.op().data.to_pyarrow(t.schema()).to_pydict()
    assert repr(result) == repr(expected)


def test_memtable_from_mapping_of_lists_with_different_lengths():
    pytest.importorskip("pandas")

    with pytest.raises(ValueError, match="same length"):
        ibis.memtable({"a": [1], "b": [1, 2]})


def test_memtable_filter():
    pytest.importorskip("pandas")
    # Mostly just a smoketest, this used to error on construction
    t = ibis.memtable([(1, 2), (3, 4), (5, 6)], columns=["x", "y"])
    expr = t.filter(t.x > 1)
    assert expr.columns == ("x", "y")


def test_default_backend_with_unbound_table():
    t = ibis.table(dict(a="int"), name="t")
    expr = t.a.sum()

    with pytest.raises(
        com.IbisError,
        match="Expression contains unbound tables",
    ):
        assert expr.execute()


@pytest.mark.parametrize("value", [True, False])
def test_filter_with_literal(value):
    t = ibis.table(dict(a="string"))
    filt = t.filter(ibis.literal(value))
    assert filt.op() == ops.Filter(parent=t, predicates=[ibis.literal(value)])

    # ints are invalid predicates
    int_val = ibis.literal(int(value))
    with pytest.raises(ValidationError):
        t.filter(int_val)


def test_cast():
    t = ibis.table(dict(a="int", b="string", c="float"), name="t")

    assert t.cast({"a": "string"}).equals(t.mutate(a=t.a.cast("string")))

    with pytest.raises(
        com.IbisError, match=r"fields that are not in the table: .+'d'.+"
    ):
        t.cast({"d": "array<int>"}).equals(t.select())

    assert t.cast(ibis.schema({"a": "string", "b": "int"})).equals(
        t.mutate(a=t.a.cast("string"), b=t.b.cast("int"))
    )
    assert t.cast([("a", "string"), ("b", "float")]).equals(
        t.mutate(a=t.a.cast("string"), b=t.b.cast("float"))
    )


def test_pivot_longer():
    diamonds = ibis.table(
        {
            "carat": "float64",
            "cut": "string",
            "color": "string",
            "clarity": "string",
            "depth": "float64",
            "table": "float64",
            "price": "int64",
            "x": "float64",
            "y": "float64",
            "z": "float64",
        },
        name="diamonds",
    )
    res = diamonds.pivot_longer(s.cols("x", "y", "z"), names_to="pos", values_to="xyz")
    assert res.schema().names == (
        "carat",
        "cut",
        "color",
        "clarity",
        "depth",
        "table",
        "price",
        "pos",
        "xyz",
    )


def test_pivot_longer_strip_prefix():
    t = ibis.table(
        dict(artist="string", track="string", wk1="int", wk2="int", wk3="int")
    )
    expr = t.pivot_longer(
        s.startswith("wk"),
        names_to="week",
        names_pattern=r"wk(.+)",
        names_transform=int,
        values_to="rank",
        values_transform=_.cast("int"),
    )
    schema = ibis.schema(dict(artist="string", track="string", week="int8", rank="int"))
    assert expr.schema() == schema


def test_pivot_longer_pluck_regex():
    t = ibis.table(
        dict(artist="string", track="string", x_wk1="int", x_wk2="int", x_wk3="int")
    )
    expr = t.pivot_longer(
        s.matches("^.+wk.$"),
        names_to=["other_var", "week"],
        names_pattern=r"(.)_wk(\d)",
        names_transform=dict(other_var=str.upper, week=int),
        values_to="rank",
        values_transform=_.cast("int"),
    )
    schema = ibis.schema(
        dict(
            artist="string", track="string", other_var="string", week="int8", rank="int"
        )
    )
    assert expr.schema() == schema


def test_pivot_longer_no_match():
    t = ibis.table(
        dict(artist="string", track="string", x_wk1="int", x_wk2="int", x_wk3="int")
    )
    with pytest.raises(
        com.IbisInputError, match="Selector returned no columns to pivot on"
    ):
        t.pivot_longer(
            s.matches("foo"),
            names_to=["other_var", "week"],
            names_pattern=r"(.)_wk(\d)",
            names_transform=dict(other_var=str.upper, week=int),
            values_to="rank",
            values_transform=_.cast("int"),
        )


def test_pivot_wider():
    fish = ibis.table({"fish": "int", "station": "string", "seen": "int"}, name="fish")
    res = fish.pivot_wider(
        names=["Release", "Lisbon"], names_from="station", values_from="seen"
    )
    assert res.schema().names == ("fish", "Release", "Lisbon")
    with pytest.raises(com.IbisInputError, match=r"Columns .+ are not present in"):
        fish.pivot_wider(names=["Release", "Lisbon"], values_from="seen")


def test_invalid_deferred():
    t = ibis.table(dict(value="int", lagged_value="int"), name="t")

    with pytest.raises(ValidationError):
        ops.Greatest((t.value, ibis._.lagged_value))


@pytest.mark.parametrize("keep", ["last"])
def test_invalid_distinct(keep):
    t = ibis.table(dict(a="int"), name="t")
    with pytest.raises(com.IbisError, match="Only keep='first'"):
        t.distinct(keep=keep)


def test_invalid_keep_distinct():
    t = ibis.table(dict(a="int", b="string"), name="t")
    with pytest.raises(com.IbisError, match="Invalid value for `keep`:"):
        t.distinct(on="a", keep="invalid")


def test_invalid_distinct_empty_key():
    t = ibis.table(dict(a="int", b="string"), name="t")
    with pytest.raises(com.IbisInputError):
        t.distinct(on="c", keep="first")


def test_unbind_with_namespace():
    schema = ibis.schema({"a": "int"})
    ns = ops.Namespace(catalog="catalog", database="database")

    t_op = ops.DatabaseTable(name="t", schema=schema, source=None, namespace=ns)
    t = t_op.to_expr()
    s = t.unbind()

    expected = ops.UnboundTable(name="t", schema=schema, namespace=ns).to_expr()

    assert s.op() == expected.op()
    assert s.equals(expected)


def test_table_bind():
    def eq(left, right):
        assert isinstance(left, tuple)
        assert isinstance(right, tuple)
        return all(a.equals(b) for a, b in zip(left, right))

    t = ibis.table({"a": "int", "b": "string"}, name="t")

    # boolean literals
    exprs = t.bind(True, False)
    expected = (ibis.literal(True), ibis.literal(False))
    assert eq(exprs, expected)

    # int literals
    exprs = t.bind(1, 2)
    expected = (ibis.literal(1), ibis.literal(2))
    assert eq(exprs, expected)

    # lambda input
    exprs = t.bind(lambda t: t.a, lambda t: t.b, lambda _: 2)
    expected = (t.a, t.b, ibis.literal(2))
    assert eq(exprs, expected)

    # deferred input
    exprs = t.bind(_.a, _.b)
    expected = (t.a, t.b)
    assert eq(exprs, expected)

    # single table arg
    exprs = t.bind(t)
    expected = (t.a, t.b)
    assert eq(exprs, expected)

    # single selector arg
    exprs = t.bind(s.all())
    expected = (t.a, t.b)
    assert eq(exprs, expected)

    # single tuple arg
    exprs = t.bind((1, "a"))
    expected = (ibis.literal(1), t.a)
    assert eq(exprs, expected)

    # generator arg
    exprs = t.bind(c for c in (1, "a"))
    expected = (ibis.literal(1), t.a)
    assert eq(exprs, expected)

    # single list arg
    exprs = t.bind([1, 2, "b"])
    expected = (ibis.literal(1), ibis.literal(2), t.b)
    assert eq(exprs, expected)

    # single list arg with kwargs
    exprs = t.bind([1], b=2)
    expected = (ibis.literal(1), ibis.literal(2).name("b"))
    assert eq(exprs, expected)

    # single dict arg
    exprs = t.bind({"c": 1, "d": 2})
    expected = (ibis.literal(1).name("c"), ibis.literal(2).name("d"))
    assert eq(exprs, expected)

    # single dict arg with kwargs
    exprs = t.bind({"c": 1}, d=2)
    expected = (ibis.literal(1).name("c"), ibis.literal(2).name("d"))
    assert eq(exprs, expected)

    # single dict arg with overlapping kwargs
    exprs = t.bind({"c": 1, "d": 2}, c=2)
    expected = (ibis.literal(2).name("c"), ibis.literal(2).name("d"))
    assert eq(exprs, expected)

    # kwargs cannot cannot produce more than one value
    with pytest.raises(com.IbisInputError):
        t.bind(alias=t)
    with pytest.raises(com.IbisInputError):
        t.bind(alias=s.all())

    # multiple args
    exprs = t.bind(t, ["a", "b"], {"c": 1}, d=2)
    expected = (
        t.a,
        t.b,
        ibis.literal(["a", "b"]),
        ibis.literal({"c": 1}),
        ibis.literal(2).name("d"),
    )
    assert eq(exprs, expected)

    # no args
    assert t.bind() == ()

    def utter_failure(_):
        raise ValueError("¡moo!")

    with pytest.raises(ValueError, match="¡moo!"):
        t.bind(foo=utter_failure)


# TODO: remove when dropna is fully deprecated
def test_table_dropna_depr_warn():
    t = ibis.table(schema={"a": "int", "b": "str"})
    with pytest.warns(FutureWarning, match="v9.1"):
        t.dropna()


# TODO: remove when fillna is fully deprecated
def test_table_fillna_depr_warn():
    t = ibis.table(schema={"a": "int", "b": "str"})
    with pytest.warns(FutureWarning, match="v9.1"):
        t.fillna({"b": "missing"})


def test_dummy_table_disallows_aliases():
    values = {"one": ops.Alias(ops.Literal(1, dtype=dt.int64), name="two")}

    with pytest.raises(ValidationError):
        ops.DummyTable(values)
