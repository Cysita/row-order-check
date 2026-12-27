"""Compare by explicit output keys. Never sort or coerce a mixed column."""

from dataclasses import dataclass

import pandas as pd

from ._report import Change


def validate_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("expected a pandas DataFrame")
    if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns):
        raise ValueError("expected unique, flat string column names")


@dataclass(frozen=True)
class _Key:
    # Compare all type tags before values. Mixed numeric equality can round
    # large integers, and True, 1 and 1.0 can even have the same hash.
    types: tuple[type, ...]
    values: tuple

    @classmethod
    def of(cls, values: tuple) -> "_Key":
        return cls(tuple(map(type, values)), values)


@dataclass
class Snapshot:
    columns: dict[str, tuple]
    dtypes: dict[str, object]
    positions: dict[_Key, int]


def snapshot(frame: pd.DataFrame, key: tuple[str, ...]) -> Snapshot:
    """Detach scalar values before calling a function that may reuse its output."""
    validate_frame(frame)
    for name in key:
        if name not in frame:
            raise ValueError(f"missing output key column {name!r}")

    # Extract columns separately. iterrows() can cast integers to floats.
    columns = {}
    for name in frame:
        values = tuple(frame[name].array)
        if not all(pd.api.types.is_scalar(x) for x in values):
            raise ValueError(f"expected scalar output cells in {name!r}")
        columns[name] = values

    # Within one table, continue rejecting ambiguous duplicates such as
    # True and 1. Across tables, require exact component types as well.
    positions = {}
    for i, identity in enumerate(zip(*(columns[k] for k in key))):
        if any(pd.isna(x) for x in identity):
            raise ValueError(f"null output key {key!r} at output position {i}")
        if identity in positions:
            raise ValueError(
                f"duplicate output key {key!r} at output positions {positions[identity]} and {i}"
            )
        positions[identity] = i
    typed_positions = {_Key.of(values): i for values, i in positions.items()}
    return Snapshot(columns, frame.dtypes.to_dict(), typed_positions)


def _kind(a, b):
    missing_a, missing_b = pd.isna(a), pd.isna(b)
    if missing_a or missing_b:
        return "missing" if missing_a != missing_b else None
    if type(a) is not type(b):
        return "type"
    return "value" if a != b else None


def differences(a: Snapshot, b: Snapshot) -> tuple[Change, ...]:
    changes = []
    for name in a.columns:
        if name not in b.columns:
            changes.append(Change("column lost", None, name))
    for name in b.columns:
        if name not in a.columns:
            changes.append(Change("column added", None, name))
    for key in a.positions:
        if key not in b.positions:
            changes.append(Change("key lost", key.values, None))
    for key in b.positions:
        if key not in a.positions:
            changes.append(Change("key added", key.values, None))

    for name, left in a.columns.items():
        if name not in b.columns:
            continue
        right = b.columns[name]
        if not pd.api.types.is_dtype_equal(a.dtypes[name], b.dtypes[name]):
            changes.append(Change("dtype", None, name, a.dtypes[name], b.dtypes[name]))
        for key, i in a.positions.items():
            j = b.positions.get(key)
            if j is not None:
                kind = _kind(left[i], right[j])
                if kind:
                    changes.append(Change(kind, key.values, name, left[i], right[j]))
    return tuple(changes)


def matches(anchor: Change, candidate: Change) -> bool:
    """Keep a specific difference during shrinking, including its direction."""
    if (anchor.kind, anchor.column) != (candidate.kind, candidate.column):
        return False
    if anchor.key is None or candidate.key is None:
        if anchor.key is not candidate.key:
            return False
    elif _Key.of(anchor.key) != _Key.of(candidate.key):
        return False
    if anchor.kind == "dtype":
        return pd.api.types.is_dtype_equal(anchor.before, candidate.before) and (
            pd.api.types.is_dtype_equal(anchor.after, candidate.after)
        )
    return (
        _kind(anchor.before, candidate.before) is None
        and _kind(anchor.after, candidate.after) is None
    )
