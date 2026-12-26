from __future__ import annotations

import pandas as pd
import pandas.testing as tm

import ibis


def test_shared_join_keys_are_stable(con, mocker):
    import polars as pl

    left = ibis.memtable({"key": [1, 2], "value": [10, 20]})
    right = ibis.memtable({"key": [1, 2]})
    shared = left.join(right, "key")
    totals = shared.group_by("key").agg(total=shared.value.sum())
    expr = totals.join(shared, "key").order_by("key")
    spy = mocker.spy(pl.LazyFrame, "join")

    plan = con.compile(expr)

    # Both occurrences of the shared join must have equivalent keys.
    first, second, _ = spy.call_args_list
    for side in ("left_on", "right_on"):
        assert first.kwargs[side] == second.kwargs[side]
    assert plan.collect().rows() == [(1, 10, 10), (2, 20, 20)]


def test_join_key_name_collisions(con):
    t = ibis.memtable(
        {
            "key": [2, 1, 1, None],
            "ibis_on_left_0": [2, 1, 2, 3],
            "ibis_on_right_0": [20, 10, 11, 30],
        },
        schema={"key": "int64", "ibis_on_left_0": "int64", "ibis_on_right_0": "int64"},
    )
    other = t.view()
    expr = (
        t.join(other, [t.key == other.key, t.key == other.ibis_on_left_0])
        .select(t.ibis_on_left_0, other.ibis_on_right_0)
        .order_by("ibis_on_left_0", "ibis_on_right_0")
    )

    result = con.to_polars(expr)
    expected = pd.DataFrame(
        {"ibis_on_left_0": [1, 2, 2], "ibis_on_right_0": [10, 10, 20]}
    )
    tm.assert_frame_equal(result.to_pandas(), expected)


def test_memtable_join_calculated_key_preserves_values(con):
    left = ibis.memtable({"key": [1, 2], "left_value": [10, 20]})
    right = ibis.memtable({"key": [2, 3], "right_value": [200, 300]})
    expr = (
        left.join(right, left.key + 1 == right.key)
        .select(left.key, left.left_value, right.right_value)
        .order_by("key")
    )

    result = con.execute(expr)

    assert result.to_dict(orient="records") == [
        {"key": 1, "left_value": 10, "right_value": 200},
        {"key": 2, "left_value": 20, "right_value": 300},
    ]


def test_memtable_join(con):
    t1 = ibis.memtable({"x": [1, 2, 3], "y": [4, 5, 6], "z": ["a", "b", "c"]})
    t2 = ibis.memtable({"x": [3, 2, 1], "y": [7, 8, 9], "z": ["d", "e", "f"]})
    expr = t1.join(t2, "x")

    result = con.execute(expr)
    expected = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "y": [4, 5, 6],
            "z": ["a", "b", "c"],
            "y_right": [9, 8, 7],
            "z_right": ["f", "e", "d"],
        }
    )

    left = result.sort_values("x").reset_index(drop=True)
    right = expected.sort_values("x").reset_index(drop=True)
    tm.assert_frame_equal(left, right)


def test_memtable_join_left(con):
    t1 = ibis.memtable({"x": [1, 2, 3], "y": [4, 5, 6], "z": ["a", "b", "c"]})
    t2 = ibis.memtable({"x": [3, 2, 1], "y": [7, 8, 9], "z": ["d", "e", "f"]})
    expr = t1.join(t2, "x", how="left")

    result = con.execute(expr)
    expected = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "y": [4, 5, 6],
            "z": ["a", "b", "c"],
            "x_right": [1, 2, 3],
            "y_right": [9, 8, 7],
            "z_right": ["f", "e", "d"],
        }
    )

    left = result.sort_values("x").reset_index(drop=True)
    right = expected.sort_values("x").reset_index(drop=True)
    tm.assert_frame_equal(left, right)


def test_memtable_join_cross(con):
    t1 = ibis.memtable({"x": [1, 2, 3], "y": [4, 5, 6], "z": ["a", "b", "c"]})
    t2 = ibis.memtable({"x": [3, 2, 1], "y": [7, 8, 9], "z": ["d", "e", "f"]})
    expr = t1.join(t2, how="cross")

    result = con.execute(expr)
    expected = pd.DataFrame(
        {
            "x": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "y": [4, 4, 4, 5, 5, 5, 6, 6, 6],
            "z": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
            "x_right": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "y_right": [9, 8, 7, 9, 8, 7, 9, 8, 7],
            "z_right": ["f", "e", "d", "f", "e", "d", "f", "e", "d"],
        }
    )

    left = result.sort_values(["x", "x_right"]).reset_index(drop=True)
    right = expected.sort_values(["x", "x_right"]).reset_index(drop=True)
    tm.assert_frame_equal(left, right)
