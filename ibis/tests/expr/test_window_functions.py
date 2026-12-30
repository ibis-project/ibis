from __future__ import annotations

import pytest
from pytest import param

import ibis
import ibis.expr.operations as ops
from ibis import _
from ibis.common.exceptions import ExpressionError, IbisTypeError


def test_mutate_with_analytic_functions(alltypes):
    t = alltypes.limit(1000)

    f = t.f
    g = t.group_by(t.g).order_by(t.f)

    exprs = [
        f.lag(),
        f.lead(),
        f.rank(),
        f.dense_rank(),
        f.percent_rank(),
        f.ntile(7),
        f.first(),
        f.last(),
        f.first().over(ibis.window(preceding=10)),
        f.first().over(ibis.window(following=10)),
        ibis.row_number(),
        f.cumsum(),
        f.cummean(),
        f.cummin(),
        f.cummax(),
        # boolean cumulative reductions
        (f == 0).cumany(),
        (f == 0).cumall(),
        f.sum(),
        f.mean(),
        f.min(),
        f.max(),
    ]

    exprs = [expr.name(f"e{i:d}") for i, expr in enumerate(exprs)]
    proj = g.mutate(exprs)

    values = list(proj.op().values.values())
    for field in values[len(t.schema()) :]:
        assert isinstance(field, ops.WindowFunction)


def test_value_over_api(alltypes):
    t = alltypes

    w1 = ibis.window(rows=(0, 1), group_by=t.g, order_by=[t.f, t.h])
    w2 = ibis.window(range=(-1, 1), group_by=[t.g, t.a], order_by=[t.f])

    expr = t.f.sum().over(rows=(0, 1), group_by=t.g, order_by=[t.f, t.h])
    expected = t.f.sum().over(w1)
    assert expr.equals(expected)

    expr = t.f.sum().over(range=(-1, 1), group_by=[t.g, t.a], order_by=[t.f])
    expected = t.f.sum().over(w2)
    assert expr.equals(expected)


def test_conflicting_window_boundaries(alltypes):
    t = alltypes

    with pytest.raises(ExpressionError, match="Unable to merge windows"):
        t.f.cumsum().over(rows=(0, 1))


def test_over_with_invalid_window_type(alltypes):
    with pytest.raises(IbisTypeError, match="Expected a window specification, got int"):
        alltypes.f.sum().over(5)


def test_rank_followed_by_over_call_merge_frames(alltypes):
    t = alltypes
    expr1 = t.f.percent_rank().over(ibis.window(group_by=t.f.notnull()))
    expr2 = ibis.percent_rank().over(group_by=t.f.notnull(), order_by=t.f)
    assert expr1.equals(expr2)


@pytest.fixture
def abcd():
    return ibis.table({"a": "int64", "b": "int64", "c": "int64", "d": "int64"})


@pytest.mark.parametrize(
    "agg",
    [
        lambda c, **kw: c.first(**kw),
        lambda c, **kw: c.last(**kw),
        lambda c, **kw: c.collect(**kw),
        lambda c, **kw: c.cast("string").group_concat(**kw),
    ],
    ids=["first", "last", "collect", "group_concat"],
)
@pytest.mark.parametrize(
    ("inner", "outer", "expected"),
    [
        param("d", None, ["d"], id="inner_only"),
        param(None, "b", ["b"], id="outer_only"),
        param("d", "b", ["d", "b"], id="inner_first"),
        param("d", ["b", "d"], ["d", "b"], id="duplicate"),
        param(
            ibis.desc("d"),
            ["b", ibis.asc("d")],
            [ibis.desc("d"), "b"],
            id="conflicting_direction",
        ),
        param(
            _.b + 1, "b", [_.b + 1, "b"], id="different_expression_of_the_same_column"
        ),
    ],
)
def test_reduction_order_by_is_merged_into_window(abcd, agg, inner, outer, expected):
    t = abcd
    ordered = agg(t.c, order_by=inner)
    expected = agg(t.c).over(group_by="a", order_by=expected)

    assert ordered.over(group_by="a", order_by=outer).equals(expected)

    grouped = t.group_by("a")
    if outer is not None:
        grouped = grouped.order_by(outer)
    assert grouped.mutate(x=ordered).equals(t.mutate(x=expected))


@pytest.mark.parametrize("frame", [{"rows": (-1, 0)}, {"range": (-1, 0)}])
def test_reduction_order_by_with_bounded_frame(abcd, frame):
    t = abcd
    ordered = t.c.collect(order_by="d")

    with pytest.raises(ExpressionError, match="conflicts with"):
        ordered.over(order_by="b", **frame)
    with pytest.raises(ExpressionError, match="conflicts with"):
        ordered.over(order_by=ibis.desc("d"), **frame)

    # not ambiguous
    for outer in (None, "d", ["d", "b"]):
        expected = t.c.collect().over(order_by=outer or "d", **frame)
        assert ordered.over(order_by=outer, **frame).equals(expected)


def test_chained_over_merges_order_by(abcd):
    t = abcd
    expr = t.c.sum().over(order_by=[t.b, t.d]).over(order_by=[t.a, t.b])
    assert expr.equals(t.c.sum().over(order_by=[t.a, t.b, t.d]))
