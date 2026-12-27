from functools import partial

import pandas as pd
import pytest

from row_order_check import OrderCheckError, assert_order_invariant, check_order
from row_order_check.__main__ import parse_dates, read_skus


def test_date_inference_and_explicit_format():
    source = pd.DataFrame({"id": ["A", "B"], "raw": ["04/05/2026", "13/05/2026"]})
    with (
        pytest.warns(UserWarning, match="Parsing dates"),
        pytest.raises(OrderCheckError) as exc,
    ):
        assert_order_invariant(source, parse_dates, key="id")

    result = exc.value.report
    assert result.status == "changed"
    assert "2026-04-05 -> 2026-05-04" in str(exc.value)
    assert "NaT -> 2026-05-13" in str(exc.value)
    a, b = result.case.changes
    assert (a.key, a.column, a.kind) == (("A",), "day", "value")
    assert (b.key, b.kind) == (("B",), "missing")
    assert pd.isna(b.before) and b.after == pd.Timestamp("2026-05-13")

    fixed = partial(parse_dates, fmt="%d/%m/%Y")
    assert_order_invariant(source, fixed, key="id")
    assert fixed(source).day.tolist() == [
        pd.Timestamp("2026-05-04"),
        pd.Timestamp("2026-05-13"),
    ]


def test_first_non_null_probe_shrinks_a_sparse_feed():
    source = pd.DataFrame({"id": range(1000), "raw": [None] * 1000})
    source.loc[[113, 799], "raw"] = ["04/05/2026", "13/05/2026"]
    with pytest.warns(UserWarning, match="Parsing dates"):
        result = check_order(source, parse_dates, key="id", shrink=2)
    assert result.shrink_attempts == 2
    assert result.full_case.before == tuple(range(1000))
    assert result.case.before == (113, 799)
    assert result.case.after == (799, 113)
    assert "1000 -> 2 rows" in str(result)


def test_csv_chunk_inference_reduces_to_three_rows_and_replays():
    source = pd.DataFrame({"id": list("ABCD"), "sku": ["00127", "00420", "K317", "00100"]})
    # A reverse-only check misses it. The two original pairs remain together.
    assert check_order(source, read_skus, key="id", trials=1).ok
    result = check_order(source, read_skus, key="id")
    assert result.status == "changed"
    assert result.permutations == 2
    assert result.full_case.after == (2, 0, 1, 3)
    assert result.case.before == (0, 1, 2)
    assert result.case.after == (2, 0, 1)
    (change,) = result.case.changes
    assert (change.key, change.column, change.kind) == (("A",), "sku", "type")
    assert (change.before, change.after) == (127, "00127")

    left, right = result.case.inputs(source)
    a = read_skus(left).set_index("id")
    b = read_skus(right).set_index("id")
    assert a.sku.dtype == b.sku.dtype == object
    assert (a.at["A", "sku"], b.at["A", "sku"]) == (127, "00127")
    fixed = partial(read_skus, dtype={"sku": "string"})
    assert_order_invariant(source, fixed, key="id", trials=23)
    assert fixed(source).sku.tolist() == source.sku.tolist()


def test_group_selection_needs_an_explicit_tie_breaker():
    rows = pd.DataFrame({"account": ["a", "b", "a"], "revision": [1, 1, 2], "qty": [4, 2, 8]})

    def latest(frame):
        return frame.drop_duplicates("account", keep="last")[["account", "qty"]]

    result = check_order(rows, latest, key="account")
    assert result.case.before == (0, 2)
    (change,) = result.case.changes
    assert (change.before, change.after) == (8, 4)
    assert_order_invariant(rows, lambda d: latest(d.sort_values("revision")), key="account")
