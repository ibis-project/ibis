from __future__ import annotations

import datetime
from functools import partial
from typing import TYPE_CHECKING, Any

import dateutil.parser
import pandas as pd
from packaging.version import parse as vparse

from ibis.common.numeric import normalize_decimal
from ibis.formats.pandas import PandasData

if TYPE_CHECKING:
    from collections.abc import Iterable

    import ibis.expr.datatypes as dt

# The "mixed" format was added in pandas 2
_DATETIME_FORMAT = "mixed" if vparse(pd.__version__) >= vparse("2.0.0") else None


class SQLitePandasData(PandasData):
    @classmethod
    def convert_Timestamp(cls, s, dtype, pandas_type):
        """A more flexible timestamp parser.

        This handles the valid formats supported by SQLite.
        See https://sqlite.org/lang_datefunc.html#time_values for more info.
        """
        try:
            return super().convert_Timestamp(s, dtype, pandas_type)
        except ValueError:
            # Parsing failed, try a more relaxed parser
            return pd.to_datetime(s, format=_DATETIME_FORMAT, utc=True)


def _parse_datetime(text: str) -> datetime.datetime:
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        # slower, but takes the other formats. The default date is the one that
        # SQLite uses for a time without a date.
        return dateutil.parser.parse(text, default=datetime.datetime(2000, 1, 1))


def _parse_date(text: str) -> datetime.date:
    return _parse_datetime(text).date()


def _parse_time(text: str) -> datetime.time:
    return _parse_datetime(f"2000-01-01 {text}").time()


def convert_values(values: Iterable[Any], dtype: dt.DataType) -> Iterable[Any]:
    """Convert the values of a column to the ones that pyarrow takes for its type.

    SQLite has no types for dates, decimals or booleans, so the driver returns
    them as integers, floats or text. pyarrow doesn't take those as they are:

    | column type     | the driver returns      | pyarrow needs                   |
    | --------------- | ----------------------- | ------------------------------- |
    | `TIMESTAMP`     | `"2022-01-02 03:04:05"` | `datetime(2022, 1, 2, 3, 4, 5)` |
    | `DECIMAL(4, 2)` | `1.5`                   | `Decimal("1.50")`               |
    | `BOOLEAN`       | `1`                     | `True`                          |
    """
    if dtype.is_integer() or dtype.is_binary():
        return values
    elif dtype.is_boolean():
        return [bool(v) if isinstance(v, (int, float)) else v for v in values]
    elif dtype.is_floating():
        return [float(v) if isinstance(v, int) else v for v in values]
    elif dtype.is_decimal():
        convert = partial(
            normalize_decimal,
            precision=dtype.precision,
            scale=dtype.scale,
            strict=False,
        )
    elif dtype.is_temporal():
        values = [None if v == "" else v for v in values]
        if dtype.is_date():
            convert = _parse_date
        elif dtype.is_time():
            convert = _parse_time
        else:
            # a datetime can't hold nanoseconds
            convert = pd.Timestamp if (dtype.scale or 0) > 6 else _parse_datetime
    else:
        # these are text, but some columns, like JSON, store numbers as numbers
        return [str(v) if isinstance(v, (int, float)) else v for v in values]

    return [None if v is None else convert(v) for v in values]
