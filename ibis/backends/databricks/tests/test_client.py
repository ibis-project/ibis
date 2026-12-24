from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ibis.backends.databricks import Backend


@pytest.mark.parametrize(
    ("catalog", "force", "expected"),
    [
        (None, False, "CREATE SCHEMA `my_db`"),
        (None, True, "CREATE SCHEMA IF NOT EXISTS `my_db`"),
        ("my_cat", True, "CREATE SCHEMA IF NOT EXISTS `my_cat`.`my_db`"),
    ],
)
def test_create_database_sql(catalog, force, expected):
    raw_con = MagicMock()
    cursor = raw_con.cursor.return_value.__enter__.return_value
    con = Backend.from_connection(raw_con)

    con.create_database("my_db", catalog=catalog, force=force)

    cursor.execute.assert_called_once_with(expected)


@pytest.mark.parametrize(
    ("catalog", "force", "expected"),
    [
        (None, False, "DROP SCHEMA `my_db`"),
        (None, True, "DROP SCHEMA IF EXISTS `my_db`"),
        ("my_cat", True, "DROP SCHEMA IF EXISTS `my_cat`.`my_db`"),
    ],
)
def test_drop_database_sql(catalog, force, expected):
    raw_con = MagicMock()
    cursor = raw_con.cursor.return_value.__enter__.return_value
    con = Backend.from_connection(raw_con)

    con.drop_database("my_db", catalog=catalog, force=force)

    cursor.execute.assert_called_once_with(expected)
