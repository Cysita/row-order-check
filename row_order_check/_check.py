"""Bounded search, repeated observations and witness reduction."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import pandas as pd

from ._compare import Snapshot, differences, matches, snapshot, validate_frame
from ._orders import Order, fresh, probes
from ._report import Case, OrderCheckError, Report, Status

Transform = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class _Failure:
    status: Literal["invalid", "error"]
    detail: str


class _Issue(Exception):
    """A run could not be compared reliably."""

    def __init__(self, status: Status, case: Case, detail: str) -> None:
        self.status = status
        self.case = case
        self.detail = detail
        super().__init__(detail)


def _compare(a: Snapshot, b: Snapshot, before: Order, after: Order) -> Case:
    try:
        return Case(before, after, differences(a, b))
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise _Issue("invalid", Case(before, after), f"Cannot compare outputs: {exc}") from exc


@dataclass
class _Runner:
    frame: pd.DataFrame
    transform: Transform
    key: tuple[str, ...]

    def once(self, order: Order) -> Snapshot | _Failure:
        try:
            data = fresh(self.frame, order)
        except Exception as exc:  # noqa: BLE001 - user-defined objects can fail during deepcopy
            return _Failure("invalid", f"Cannot copy input: {exc}")
        try:
            result = self.transform(data)
        except Exception as exc:  # noqa: BLE001 - classify callback errors, including user exceptions
            return _Failure("error", f"{type(exc).__name__}: {exc}")
        try:
            return snapshot(result, self.key)
        except (ValueError, TypeError, ArithmeticError) as exc:
            return _Failure("invalid", str(exc))

    def repeat(self, order: Order, first: Snapshot | _Failure) -> Snapshot:
        second = self.once(order)
        if isinstance(first, _Failure) or isinstance(second, _Failure):
            if isinstance(first, _Failure) and first == second:
                raise _Issue(first.status, Case(order, order), first.detail)
            outcomes = [
                x.detail if isinstance(x, _Failure) else "success" for x in (first, second)
            ]
            raise _Issue("unstable", Case(order, order), "Same input: " + " -> ".join(outcomes))
        case = _compare(first, second, order, order)
        if case.changes:
            raise _Issue("unstable", case, "Repeated calls on the same input disagree.")
        return first

    def baseline(self, order: Order) -> Snapshot:
        return self.repeat(order, self.once(order))

    def trial(self, before: Order, base: Snapshot, after: Order) -> tuple[Case, bool]:
        other = self.repeat(after, self.once(after))
        case = _compare(base, other, before, after)
        if case.changes:
            # Check both orders again, interleaved. This catches state that
            # changes between blocks of repeated calls.
            self.repeat(before, base)
            self.repeat(after, other)
        moved = tuple(base.positions) != tuple(other.positions)
        return case, moved


def _subsets(frame: pd.DataFrame, case: Case) -> Iterator[Order]:
    rows = case.before
    # First-row inference often needs exactly the two competing first rows.
    if rows[0] != case.after[0]:
        yield (rows[0], case.after[0])
    # Inference can skip a long run of blanks. Test competing first non-null
    # records even if neither sits at an edge of the full frame.
    for name in frame:
        present = frame[name].notna().to_numpy()
        left = next((i for i in rows if present[i]), None)
        right = next((i for i in case.after if present[i]), None)
        if left is not None and right is not None and left != right:
            yield tuple(sorted((left, right)))
    width = (len(rows) + 1) // 2
    while width:
        for start in range(0, len(rows), width):
            yield rows[:start] + rows[start + width :]
        width //= 2


def _shrink(runner: _Runner, case: Case, budget: int) -> tuple[Case, int]:
    # Prefer a concrete changed cell over a change in the column's dtype.
    anchor = next(
        (c for c in case.changes if c.kind in ("value", "type", "missing")), case.changes[0]
    )
    seen = set()
    while len(case.before) > 2 and len(seen) < budget:
        for before in _subsets(runner.frame, case):
            if len(seen) >= budget:
                break
            if len(before) < 2 or before in seen:
                continue
            keep = set(before)
            after = tuple(i for i in case.after if i in keep)
            if before == after:
                continue
            seen.add(before)
            try:
                smaller, _ = runner.trial(before, runner.baseline(before), after)
            except _Issue:
                # Deleting rows can invalidate a fixture. Never substitute an
                # exception, ambiguous key or unstable result for the witness.
                continue
            if any(matches(anchor, change) for change in smaller.changes):
                case = smaller
                break
        else:
            break
    return case, len(seen)


def _validate_order(order: Sequence[int], size: int) -> Order:
    items = tuple(order)
    if (
        len(items) != size
        or any(isinstance(i, bool) or not isinstance(i, Integral) for i in items)
        or sorted(items) != list(range(size))
        or items == tuple(range(size))
    ):
        raise ValueError("order must be a non-identity permutation of all source positions")
    return tuple(map(int, items))


def check_order(
    frame: pd.DataFrame,
    transform: Transform,
    *,
    key: str | Sequence[str],
    trials: int = 12,
    seed: int = 0,
    shrink: int = 32,
    order: Sequence[int] | None = None,
) -> Report:
    """Check a deterministic DataFrame transform using unique, non-null output keys.

    Key components must match in both scalar type and value across replays.
    Each call sees a private copy with a fresh RangeIndex. Try up to `trials`
    distinct permutations, or just the supplied positional `order`. On the first
    reproducible difference, try up to `shrink` smaller inputs. Zero disables
    reduction. A passing sample is evidence only for the orders tried.
    """
    validate_frame(frame)
    size = len(frame)
    if size < 2:
        raise ValueError("at least two source rows are required")
    if not callable(transform):
        raise TypeError("transform must be callable")
    if not isinstance(key, (str, tuple, list)):
        raise TypeError("key must be a column name or a list or tuple of names")
    names = (key,) if isinstance(key, str) else tuple(key)
    if not names or not all(isinstance(k, str) for k in names) or len(set(names)) != len(names):
        raise ValueError("key must specify one or more distinct column names")
    if any(type(x) is not int for x in (trials, seed, shrink)) or trials < 1 or shrink < 0:
        raise ValueError(
            "trials, seed and shrink must be integers with trials >= 1 and shrink >= 0"
        )
    orders = probes(size, trials, seed)
    if order is not None:
        orders = iter([("custom order", _validate_order(order, size))])

    runner = _Runner(frame, transform, names)
    before = tuple(range(size))
    tried = moved = 0
    probe = "baseline"
    try:
        base = runner.baseline(before)
        for probe, after in orders:
            tried += 1
            case, reordered = runner.trial(before, base, after)
            if case.changes:
                smaller, attempts = _shrink(runner, case, shrink)
                return Report(
                    "changed",
                    names,
                    tried,
                    moved,
                    probe,
                    smaller,
                    case,
                    shrink_attempts=attempts,
                )
            moved += int(reordered)
    except _Issue as issue:
        return Report(
            issue.status, names, tried, moved, probe, issue.case, issue.case, issue.detail
        )
    return Report("passed", names, tried, moved, probe)


def assert_order_invariant(
    frame: pd.DataFrame,
    transform: Transform,
    *,
    key: str | Sequence[str],
    trials: int = 12,
    seed: int = 0,
    shrink: int = 32,
    order: Sequence[int] | None = None,
) -> None:
    """Raise OrderCheckError with a replayable report on any non-passing check."""
    __tracebackhide__ = True
    report = check_order(
        frame, transform, key=key, trials=trials, seed=seed, shrink=shrink, order=order
    )
    if not report.ok:
        raise OrderCheckError(report)
