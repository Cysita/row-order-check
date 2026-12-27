"""Positional replays. A source position follows its row even during reduction."""

from collections.abc import Iterator
from copy import deepcopy
from itertools import permutations
from random import Random

import pandas as pd

Order = tuple[int, ...]


def fresh(frame: pd.DataFrame, order: Order) -> pd.DataFrame:
    """Give the callback a private input with the index a new reader would see."""
    result = frame.iloc[list(order)].copy(deep=True)
    result.index = pd.RangeIndex(len(result))
    result.columns = frame.columns.copy(deep=True)
    result.attrs = deepcopy(frame.attrs)
    # pandas deep copies still share Python objects inside object columns.
    memo = {}
    for i, dtype in enumerate(result.dtypes):
        if pd.api.types.is_object_dtype(dtype):
            values = deepcopy(result.iloc[:, i].to_numpy(), memo)
            result.isetitem(i, pd.Series(values, dtype=object))
    return result


def probes(size: int, limit: int, seed: int) -> Iterator[tuple[str, Order]]:
    """Try new first records and new neighbours before seeded shuffles."""
    base = tuple(range(size))
    rng = Random(seed)

    def candidates() -> Iterator[tuple[str, Order]]:
        yield "reverse", base[::-1]
        for pos in (size // 2, 1, size - 1, size // 4, 3 * size // 4):
            yield f"move row {pos} to front", (pos,) + base[:pos] + base[pos + 1 :]
        misses = 0
        for i in range(2 * limit):
            order = tuple(rng.sample(base, size))
            if order in seen:
                misses += 1
                if misses == 8:
                    break
            else:
                yield f"shuffle {i + 1} (seed {seed})", order
        # Fill gaps after collisions, including the last few orders of tiny inputs.
        for order in permutations(base):
            yield "permutation", order

    seen = {base}
    for name, order in candidates():
        if order not in seen:
            seen.add(order)
            yield name, order
            if len(seen) > limit:
                return
