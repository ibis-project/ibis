from __future__ import annotations

import pytest

import ibis
from ibis.backends.datafusion.tests.conftest import BackendTest

pytest.importorskip("datafusion")


def test_where_multiple_conditions(alltypes, alltypes_df):
    expr = alltypes.filter(
        [
            alltypes.float_col > 0,
            alltypes.smallint_col == 9,
            alltypes.int_col < alltypes.float_col * 2,
        ]
    )
    result = expr.execute()

    expected = alltypes_df[
        (alltypes_df["float_col"] > 0)
        & (alltypes_df["smallint_col"] == 9)
        & (alltypes_df["int_col"] < alltypes_df["float_col"] * 2)
    ]

    BackendTest.assert_frame_equal(result, expected)


@pytest.mark.parametrize("keyword", ["EXCLUDE", "EXCEPT"])
def test_generic_parser_exclude(keyword):
    con = ibis.datafusion.connect(sql_parser_dialect="Generic")
    query = f'SELECT * {keyword} ("Name") FROM (SELECT 1 AS "Name", 2 AS age) t'
    assert con.sql(query).to_pyarrow().to_pydict() == {"age": [2]}


def test_parser_dialect_with_existing_session():
    import datafusion

    with pytest.raises(ValueError, match="supplied SessionContext"):
        ibis.datafusion.connect(
            datafusion.SessionContext(), sql_parser_dialect="Generic"
        )
