"""Public results and compact pytest failure messages."""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ._orders import Order, fresh

Status = Literal["passed", "changed", "unstable", "invalid", "error"]


def _display(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat().removesuffix("T00:00:00")
    if isinstance(value, (str, bytes, pd.CategoricalDtype, pd.StringDtype)):
        return repr(value)
    return str(value)


def _brief(text: str, limit: int = 72) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass(frozen=True)
class Change:
    """One difference after alignment. Key values follow the supplied key order."""

    kind: Literal[
        "value",
        "type",
        "missing",
        "dtype",
        "key lost",
        "key added",
        "column lost",
        "column added",
    ]
    key: tuple | None
    column: str | None
    before: object = None
    after: object = None

    def format(self, names: tuple[str, ...]) -> str:
        parts = []
        if self.key is not None:
            fields = []
            for name, value in zip(names, self.key):
                field = f"{name}={_brief(_display(value))}"
                if self.kind in ("key lost", "key added"):
                    field += f" ({type(value).__name__})"
                fields.append(field)
            parts.append(", ".join(fields))
        if self.column is not None:
            parts.append(repr(self.column))
        if self.kind in ("value", "type", "missing", "dtype"):
            values = [_brief(_display(x)) for x in (self.before, self.after)]
            if self.kind == "type":
                values[0] += f" ({type(self.before).__name__})"
                values[1] += f" ({type(self.after).__name__})"
            parts.append(" -> ".join(values))
        parts.append(f"[{self.kind}]")
        return "  ".join(parts)


@dataclass(frozen=True)
class Case:
    """Two orders of the same rows, in zero-based positions of the source frame."""

    before: Order
    after: Order
    changes: tuple[Change, ...] = ()

    def inputs(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Rebuild the two callback inputs from the original, unchanged frame."""
        return fresh(frame, self.before), fresh(frame, self.after)


def _positions(order: Order) -> str:
    if len(order) <= 12:
        return str(list(order))
    return f"[{', '.join(map(str, order[:6]))}, ..., {order[-2]}, {order[-1]}]"


@dataclass(frozen=True)
class Report:
    """Outcome of the search. Only a passed check has no case."""

    status: Status
    key: tuple[str, ...]
    permutations: int
    order_only: int
    probe: str
    case: Case | None = None
    full_case: Case | None = None
    detail: str = ""
    shrink_attempts: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "passed"

    def __bool__(self) -> bool:
        return self.ok

    def __str__(self) -> str:
        count = f"{self.permutations} permutation{'s' if self.permutations != 1 else ''}"
        if self.ok:
            return f"PASSED  {count} checked  |  {self.order_only} with output rows reordered"

        case = self.case
        assert case is not None and self.full_case is not None
        size = len(case.before)
        original = len(self.full_case.before)
        rows = f"{original} -> {size}" if size < original else str(size)
        lines = [f"{self.status.upper()}  {self.probe}  |  {rows} rows  |  {count} tried"]
        if self.detail:
            lines.append(f"  {_brief(self.detail, 240)}")
        if case.before == case.after:
            lines.append(f"  input positions  {_positions(case.before)}")
        else:
            lines.append(f"  A  {_positions(case.before)}  (source positions)")
            lines.append(f"  B  {_positions(case.after)}")
        if size > 12:
            lines.append("  Use report.case.inputs(df) for the complete inputs.")
        lines.extend("  " + diff.format(self.key) for diff in case.changes[:6])
        if len(case.changes) > 6:
            lines.append(f"  ... {len(case.changes) - 6} more in report.case.changes")
        return "\n".join(lines)

    # The default DataFrame notebook workflow displays repr(result).
    __repr__ = __str__


class OrderCheckError(AssertionError):
    """A failing assertion with the full report attached for replay."""

    def __init__(self, report: Report) -> None:
        self.report = report
        super().__init__(str(report))
