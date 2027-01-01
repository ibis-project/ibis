from __future__ import annotations

import decimal
import math

import pyarrow as pa
import pytest

import ibis


@pytest.mark.parametrize(
    ("idx", "expected"),
    [
        (0, [10, None, None, None, 40]),
        (-1, [30, 20, None, None, 40]),
        (5, [None, None, None, None, None]),
        (-5, [None, None, None, None, None]),
    ],
)
def test_array_index_out_of_bounds_literal(con, idx, expected):
    t = ibis.memtable(
        {
            "id": [0, 1, 2, 3, 4],
            "a": [[10, 20, 30], [None, 20], [], None, [40]],
        },
        schema={"id": "int64", "a": "array<int64>"},
    )
    res = con.to_pyarrow(t.select("id", v=t.a[idx]).order_by("id"))["v"].to_pylist()
    assert res == expected


def test_array_index_out_of_bounds_column_and_scalar(con):
    t = ibis.memtable(
        {
            "id": [0, 1, 2, 3, 4],
            "a": [[10, 20, 30], [None, 20], [], None, [40]],
            "idx": [0, -1, 0, 0, 5],
            "idx_null": [0, None, -1, 1, -5],
        },
        schema={
            "id": "int64",
            "a": "array<int64>",
            "idx": "int64",
            "idx_null": "int64",
        },
    )
    assert con.to_pyarrow(t.select("id", v=t.a[t.idx]).order_by("id"))[
        "v"
    ].to_pylist() == [10, 20, None, None, None]
    assert con.to_pyarrow(t.select("id", v=t.a[t.idx_null]).order_by("id"))[
        "v"
    ].to_pylist() == [10, None, None, None, None]
    assert con.to_pyarrow(ibis.literal([1, 2])[5]).as_py() is None
    assert con.to_pyarrow(ibis.literal([1, 2])[-5]).as_py() is None
    assert con.to_pyarrow(ibis.literal([], type="array<int64>")[0]).as_py() is None


def test_array_remove_literal_preserves_order_and_duplicates(con):
    t = ibis.memtable(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "a": [[1, 2, 1, 3, None], [2, 2, 1], [1, 2, 3], [], None, [None, None]],
        },
        schema={"id": "int64", "a": "array<int64>"},
    )

    assert con.to_pyarrow(t.select("id", v=t.a.remove(1)).order_by("id"))[
        "v"
    ].to_pylist() == [
        [2, 3, None],
        [2, 2],
        [2, 3],
        [],
        None,
        [None, None],
    ]

    assert con.to_pyarrow(
        t.select("id", v=t.a.remove(ibis.null("int64"))).order_by("id")
    )["v"].to_pylist() == [
        [1, 2, 1, 3],
        [2, 2, 1],
        [1, 2, 3],
        [],
        None,
        [],
    ]


def test_array_remove_column_and_scalar_array(con):
    t = ibis.memtable(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "a": [[1, 2, 1, 3, None], [2, 2, 1], [1, 2, 3], [], None, [None, None]],
            "x": [1, 2, 1, 1, 1, None],
        },
        schema={"id": "int64", "a": "array<int64>", "x": "int64"},
    )

    assert con.to_pyarrow(t.select("id", v=t.a.remove(t.x)).order_by("id"))[
        "v"
    ].to_pylist() == [
        [2, 3, None],
        [1],
        [2, 3],
        [],
        None,
        [],
    ]

    assert con.to_pyarrow(t.select("id", v=t.a.remove(t.x + 1)).order_by("id"))[
        "v"
    ].to_pylist() == [
        [1, 1, 3, None],
        [2, 2, 1],
        [1, 3],
        [],
        None,
        [],
    ]

    assert (
        con.to_pyarrow(t.filter(t.id < 0).select(v=t.a.remove(t.x)))["v"].to_pylist()
        == []
    )

    assert con.to_pyarrow(
        t.select("id", v=ibis.literal([1, 2, 1, 3]).remove(t.x)).order_by("id")
    )["v"].to_pylist() == [
        [2, 3],
        [1, 1, 3],
        [2, 3],
        [2, 3],
        [2, 3],
        [1, 2, 1, 3],
    ]


def test_array_remove_preserves_dtype_and_precision(con):
    t_narrow = ibis.memtable(
        {"a": [[1, 2, 1], [3, 4]], "x": [1, 2**40]},
        schema={"a": "array<int32>", "x": "int64"},
    )
    res_narrow = con.to_pyarrow(t_narrow.select(v=t_narrow.a.remove(t_narrow.x)))
    assert res_narrow["v"].to_pylist() == [[2], [3, 4]]
    assert res_narrow.schema.field("v").type.value_type == pa.int32()

    t_i64_f64 = ibis.memtable(
        {"a": [[2**53 + 1, 3], [2**63 - 1, 3]], "x": [3.0, 3.0]},
        schema={"a": "array<int64>", "x": "float64"},
    )
    res_i64_f64 = con.to_pyarrow(t_i64_f64.select(v=t_i64_f64.a.remove(t_i64_f64.x)))
    assert res_i64_f64["v"].to_pylist() == [[2**53 + 1], [2**63 - 1]]
    assert res_i64_f64.schema.field("v").type.value_type == pa.int64()

    val = decimal.Decimal("12345678901234567890.12")
    t_dec = ibis.memtable(
        {"a": [[val, decimal.Decimal("3.00")]], "x": [3.0]},
        schema={"a": "array<decimal(38, 2)>", "x": "float64"},
    )
    res_dec = con.to_pyarrow(t_dec.select(v=t_dec.a.remove(t_dec.x)))
    assert res_dec["v"].to_pylist() == [[val]]
    assert res_dec.schema.field("v").type.value_type == pa.decimal128(38, 2)

    t_ts = ibis.memtable(
        pa.table(
            {
                "a": pa.array(
                    [[1, 2000]],
                    type=pa.list_(pa.timestamp("ns")),
                ),
                "x": pa.array([2], type=pa.timestamp("us")),
            }
        )
    )
    res_ts = con.to_pyarrow(t_ts.select(v=t_ts.a.remove(t_ts.x)))
    assert res_ts.schema.field("v").type.value_type == pa.timestamp("ns")
    assert len(res_ts["v"][0]) == 1
    assert res_ts["v"][0][0].cast(pa.int64()).as_py() == 1


def test_array_remove_nan_structs_and_nested(con):
    t_nan = ibis.memtable(
        pa.table(
            {
                "a": pa.array(
                    [[1.0, float("nan"), 2.0, 1.0]],
                    type=pa.list_(pa.float64()),
                    from_pandas=False,
                ),
                "x": pa.array([1.0], type=pa.float64()),
            }
        )
    )
    res_lit = con.to_pyarrow(t_nan.select(v=t_nan.a.remove(1.0)))["v"].to_pylist()[0]
    assert len(res_lit) == 2 and math.isnan(res_lit[0]) and res_lit[1] == 2.0
    res_col = con.to_pyarrow(t_nan.select(v=t_nan.a.remove(t_nan.x)))["v"].to_pylist()[
        0
    ]
    assert len(res_col) == 2 and math.isnan(res_col[0]) and res_col[1] == 2.0

    t_struct = ibis.memtable(
        {
            "id": [0, 1, 2],
            "a": [[{"k": 1}, {"k": 2}, {"k": 1}, None], [], None],
            "x": [{"k": 1}, {"k": 2}, {"k": 1}],
        },
        schema={
            "id": "int64",
            "a": "array<struct<k: int64>>",
            "x": "struct<k: int64>",
        },
    )
    assert con.to_pyarrow(
        t_struct.select("id", v=t_struct.a.remove(t_struct.x)).order_by("id")
    )["v"].to_pylist() == [[{"k": 2}, None], [], None]

    t2d = ibis.memtable(
        {
            "id": [0, 1, 2, 3],
            "a": [[[1, 2], [3], [1, 2], None], [[1, 2]], [], None],
            "x": [[1, 2], None, [3], [1]],
        },
        schema={
            "id": "int64",
            "a": "array<array<int64>>",
            "x": "array<int64>",
        },
    )
    assert con.to_pyarrow(
        t2d.select("id", v=t2d.a.remove(ibis.literal([1, 2]))).order_by("id")
    )["v"].to_pylist() == [[[3], None], [], [], None]
    assert con.to_pyarrow(t2d.select("id", v=t2d.a.remove(t2d.x)).order_by("id"))[
        "v"
    ].to_pylist() == [[[3], None], [[1, 2]], [], None]
