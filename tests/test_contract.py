import random
from itertools import count

import numpy as np
import pandas as pd
import pytest

from row_order_check import OrderCheckError, assert_order_invariant, check_order


@pytest.fixture
def rows():
    return pd.DataFrame({"id": [1, 2, 3], "x": [9, 4, 7]}, index=[90, 90, -5])


def identity(data):
    return data


def test_output_order_is_ignored_and_small_search_exhausts(rows):
    result = check_order(rows, identity, key="id")
    assert result.status == "passed" and result.ok
    assert result.permutations == result.order_only == 5
    assert result.case is None
    sorted_result = check_order(rows, lambda d: d.sort_values("id"), key="id")
    assert sorted_result.order_only == 0
    assert sorted_result.ok


def test_composite_output_keys_and_column_order(rows):
    rows["group"] = [1, 1, 2]

    def project(data):
        columns = ["group", "x"] if data.id.iat[0] == 1 else ["x", "group"]
        return data[columns]

    assert_order_invariant(rows, project, key=["group", "x"])
    assert check_order(rows, project, key="group").status == "invalid"


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (lambda d: d[["x"]], "missing output key"),
        (lambda d: d.assign(id=None), "null output key"),
        (lambda d: d.assign(id=1), "duplicate output key"),
        (lambda d: d[["id", "id"]], "unique, flat"),
        (lambda d: d["x"], "DataFrame"),
        (lambda d: d.assign(x=[[v] for v in d.x]), "scalar"),
    ],
)
def test_invalid_outputs_never_pass(rows, step, message):
    with pytest.raises(OrderCheckError, match=message) as exc:
        assert_order_invariant(rows, step, key="id")
    assert exc.value.report.status == "invalid"
    assert not exc.value.report


def test_invalid_key_only_after_reordering(rows):
    result = check_order(rows, lambda d: d if d.id.iat[0] == 1 else d.assign(id=0), key="id")
    assert (result.status, result.probe) == ("invalid", "reverse")
    assert result.case.after == (2, 1, 0)


def test_callback_error_reports_the_failing_order(rows):
    def fail_on_reverse(data):
        if data.id.iat[0] == 3:
            raise RuntimeError("cannot read batch")
        return data

    result = check_order(rows, fail_on_reverse, key="id")
    assert result.status == "error"
    assert result.detail == "RuntimeError: cannot read batch"
    assert result.case.before == result.case.after == (2, 1, 0)


def test_mutation_is_private_even_for_nested_objects_and_metadata(rows):
    rows["tags"] = [{"labels": []} for _ in range(3)]
    rows.attrs["meta"] = {"history": []}

    def mutate(data):
        assert data.index.equals(pd.RangeIndex(3))
        assert data.tags.iat[0]["labels"] == []
        assert data.attrs["meta"]["history"] == []
        data.tags.iat[0]["labels"].append(1)
        data.attrs["meta"]["history"].append("ran")
        data["x"] += 2
        data.columns = ["id", "value", "tags"]
        return data[["id", "value"]]

    assert_order_invariant(rows, mutate, key="id")
    assert rows.tags.tolist() == [{"labels": []}] * 3
    assert rows.attrs == {"meta": {"history": []}}
    assert rows.x.tolist() == [9, 4, 7]
    assert rows.index.tolist() == [90, 90, -5]


def test_adding_and_losing_keys_and_columns(rows):
    def first(data):
        col = "left" if data.id.iat[0] == 1 else "right"
        return data.head(1).rename(columns={"x": col})

    result = check_order(rows, first, key="id", shrink=0)
    assert {c.kind for c in result.case.changes} == {
        "key added",
        "key lost",
        "column added",
        "column lost",
    }
    assert result.case == result.full_case
    assert result.shrink_attempts == 0


def test_exact_scalar_type_even_if_python_equality_and_dtype_match(rows):
    def change_type(data):
        value = True if data.id.iat[0] == 1 else 1
        return data.assign(flag=pd.Series([value] * len(data), dtype=object))

    result = check_order(rows, change_type, key="id")
    assert {c.kind for c in result.case.changes} == {"type"}
    assert "True (bool) -> 1 (int)" in str(result)


def test_missing_sentinels_are_equivalent_but_dtype_is_checked(rows):
    def missing(data):
        value = None if data.id.iat[0] == 1 else pd.NA
        return data.assign(x=pd.Series([value] * len(data), dtype=object))

    assert_order_invariant(rows, missing, key="id")
    result = check_order(
        rows, lambda d: d.astype({"x": "Int64" if d.id.iat[0] == 1 else "int64"}), key="id"
    )
    assert any(c.kind == "dtype" and c.column == "x" for c in result.case.changes)


@pytest.mark.parametrize("block", [1, 2])
def test_stateful_shared_output_is_not_an_order_bug(rows, block):
    calls = count()
    shared = pd.DataFrame({"id": [0]})

    def stateful(_):
        shared["x"] = next(calls) // block
        return shared

    result = check_order(rows, stateful, key="id")
    assert result.status == "unstable"
    assert result.case.before == result.case.after
    assert result.case.changes[0].column == "x"


def test_success_followed_by_error_is_unstable(rows):
    calls = count()

    def flaky(data):
        if next(calls):
            raise ValueError("intermittent")
        return data

    result = check_order(rows, flaky, key="id")
    assert result.status == "unstable"
    assert "intermittent" in result.detail


def test_reduction_does_not_substitute_an_error_or_an_unrelated_difference(rows):
    def step(data):
        if len(data) < 3:
            if data.id.iat[0] == 1:
                raise RuntimeError("requires more rows")
            return data.assign(other=data.id.iat[0])
        return data.assign(target=data.id.iat[0])

    result = check_order(rows, step, key="id", shrink=3)
    assert result.status == "changed"
    assert result.case == result.full_case
    assert result.shrink_attempts == 3
    assert result.case.changes[0].column == "target"


def test_shrink_keeps_large_integer_key_even_if_float_compares_equal():
    n = 2**53
    source = pd.DataFrame({"id": [float(n), n + 1, float(n)], "v": [3, 4, 5]}, dtype=object)

    def step(data):
        return pd.DataFrame({"id": [max(data.id)], "v": [data.v.iat[0]]})

    result = check_order(source, step, key="id")
    assert result.status == "changed"
    assert result.case.before == (0, 1, 2)
    for case in (result.full_case, result.case):
        (change,) = case.changes
        assert isinstance(change.key[0], np.integer) and int(change.key[0]) == n + 1
        assert (change.before, change.after) == (3, 5)


@pytest.mark.parametrize("replacement", [1, False])
def test_shrink_keeps_type_and_value_of_each_composite_key_component(rows, replacement):
    def step(data):
        flag = True if 2 in data.id.values else replacement
        return pd.DataFrame({"area": ["N"], "id": [flag], "v": [data.x.iat[0]]}, dtype=object)

    result = check_order(rows, step, key=["area", "id"])
    assert result.case.before == (0, 1, 2)
    assert result.case.changes[0].key[1] is True


@pytest.mark.parametrize("left,right", [(True, 1), (1, 1.0), (np.int64(1), 1)])
def test_alignment_never_compares_values_under_differently_typed_keys(rows, left, right):
    def step(data):
        code = left if data.id.iat[0] == 1 else right
        return pd.DataFrame({"area": ["N"], "id": [code], "v": [data.x.iat[0]]}, dtype=object)

    result = check_order(rows, step, key=["area", "id"])
    assert [c.kind for c in result.case.changes] == ["key lost", "key added"]
    lost, added = result.case.changes
    assert type(lost.key[1]) is type(left)
    assert type(added.key[1]) is type(right)
    assert f"({type(left).__name__})  [key lost]" in str(result)
    assert f"({type(right).__name__})  [key added]" in str(result)


def test_alignment_rejects_ambiguous_keys_within_one_output():
    source = pd.DataFrame({"id": [True, 1]}, dtype=object)
    assert check_order(source, identity, key="id").status == "invalid"


def test_order_only_count_distinguishes_large_numeric_keys():
    source = pd.DataFrame({"id": [np.int64(2**53 + 1), np.float64(2**53)]}, dtype=object)
    result = check_order(source, identity, key="id")
    assert result.ok and result.order_only == 1


def test_seed_locality_and_custom_order():
    source = pd.DataFrame({"id": range(11)})

    def log(seed):
        seen = []

        def record(data):
            seen.append(tuple(data.id))
            return data

        result = check_order(source, record, key="id", trials=15, seed=seed)
        assert result.ok and len(set(seen)) == 16
        return seen

    state = random.getstate()
    assert log(71) == log(71) != log(72)
    assert state == random.getstate()
    order = [4, 0, 2, 3, 1, 5, 6, 7, 8, 9, 10]
    result = check_order(source, lambda d: d.assign(first=d.id.iat[0]), key="id", order=order)
    assert result.permutations == 1
    assert result.full_case.after == tuple(order)
    assert result.case.before == (0, 4)
    assert result.case.after == (4, 0)


@pytest.mark.parametrize(
    "options",
    [
        {"order": [0, 1, 2]},
        {"order": [2, 1, 2]},
        {"order": [1, 0]},
        {"order": [1, 0, -1]},
        {"trials": 0},
        {"shrink": -1},
        {"seed": 0.3},
        {"key": []},
        {"key": ["id", "id"]},
    ],
)
def test_bad_arguments_cannot_create_vacuous_success(rows, options):
    with pytest.raises(ValueError):
        check_order(rows, identity, **{"key": "id", **options})


def test_single_row_is_not_a_check(rows):
    with pytest.raises(ValueError, match="at least two"):
        check_order(rows.head(1), identity, key="id")
