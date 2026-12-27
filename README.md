# row-order-check

**April 5 or May 4? Reverse two rows and pandas can give you both answers.**

Run a pandas step on different orders of the same records. Get a small, replayable counterexample when a value, type, missing cell or output key changes. Use it in a notebook or as a pytest assertion.

[简体中文](README.zh-CN.md) · [Try the demos](#try-it) · [Catch a CSV import bug](#where-did-the-zeros-go) · [How it works](#how-it-works)

```python
import pandas as pd
from row_order_check import check_order

df = pd.DataFrame({"id": ["A", "B"], "raw": ["04/05/2026", "13/05/2026"]})

def parse(rows):
    return rows.assign(day=pd.to_datetime(rows["raw"], errors="coerce"))

print(check_order(df, parse, key="id"))
```

```text
CHANGED  reverse  |  2 rows  |  1 permutation tried
  A  [0, 1]  (source positions)
  B  [1, 0]
  id='A'  'day'  2026-04-05 -> 2026-05-04  [value]
  id='B'  'day'  NaT -> 2026-05-13  [missing]
```

The first non-null string can set the format for the whole column. With `04/05` first, pandas inferred month/day and coerced `13/05` to `NaT`. With `13/05` first, it inferred day/month and issued a warning. The demo shows that warning. See [PDEP-4](https://pandas.pydata.org/pdeps/0004-consistent-to-datetime-parsing.html) and the [pandas 2.3.3 inference code](https://github.com/pandas-dev/pandas/blob/v2.3.3/pandas/core/tools/datetimes.py#L128-L151).

## Try it

[Download the v0.1.0 source ZIP](https://github.com/Cysita/row-order-check/archive/refs/tags/v0.1.0.zip) and extract it, or clone this repository. Open a terminal in the folder containing `pyproject.toml`. With Python 3.11+ and pandas `>=2.3.3,<4`, run the demos directly from the source tree.

```sh
python -m row_order_check
```

For a fresh virtual environment, install from this checkout with `python -m pip install ".[test]"`. The library only requires pandas. Run `python -m row_order_check csv` or `python -m row_order_check dates` for one example. Both use generated in-memory data and run the failing and corrected versions.

## Put the fix in a test

If the feed specifies day/month/year, tell the parser. Keep an expected-value assertion too. A consistently wrong conversion can pass an order check.

```python
import pandas as pd
from row_order_check import assert_order_invariant

def parse_day_first(rows):
    return rows.assign(day=pd.to_datetime(rows["raw"], format="%d/%m/%Y"))

def test_import_dates():
    rows = pd.DataFrame({"id": ["A", "B"], "raw": ["04/05/2026", "13/05/2026"]})
    assert_order_invariant(rows, parse_day_first, key="id")
    assert parse_day_first(rows).at[0, "day"] == pd.Timestamp("2026-05-04")
```

`assert_order_invariant` raises `OrderCheckError`, an `AssertionError` with the diagnostic in its message and the full `.report` attached. No pytest plugin or configuration is required.

## Where did the zeros go?

This import reads two records at a time. Reversing all four rows preserves the same pairs, so a reverse-only test passes. Moving `K317` next to `00127` changes how pandas reads that batch.

```python
from io import StringIO
import pandas as pd
from row_order_check import check_order

items = pd.DataFrame({"id": list("ABCD"), "sku": ["00127", "00420", "K317", "00100"]})

def read_skus(rows):
    stream = StringIO(rows.to_csv(index=False))
    return pd.concat(pd.read_csv(stream, chunksize=2), ignore_index=True)

report = check_order(items, read_skus, key="id")
print(report)
```

```text
CHANGED  move row 2 to front  |  4 -> 3 rows  |  2 permutations tried
  A  [0, 1, 2]  (source positions)
  B  [2, 0, 1]
  id='A'  'sku'  127 (int) -> '00127' (str)  [type]
```

| Replay | First chunk | Last chunk | SKU for A | Combined dtype |
| --- | --- | --- | --- | --- |
| A | `00127`, `00420` | `K317` | `127` as an integer | `object` |
| B | `K317`, `00127` | `00420` | `'00127'` as text | `object` |

**Both column dtypes match.** Only looking at the schema would miss the lost zeros. Set `dtype={"sku": "string"}` in [`pd.read_csv`](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) to preserve the identifiers in every chunk.

### Replay exactly what failed

```python
a, b = report.case.inputs(items)       # fresh copies of the reduced pair
print(read_skus(a).set_index("id").at["A", "sku"])  # 127
print(read_skus(b).set_index("id").at["A", "sku"])  # 00127

# Pin the original four-row order in a regression test, independent of the seed.
original = report.full_case.after
again = check_order(items, read_skus, key="id", order=original, shrink=0)
assert again.status == "changed"
```

`case.before` and `case.after` are zero-based positions in the original frame. Keep that frame unchanged for replay. The display limits long values, positions and change lists. Inspect `case.changes` for every difference, with `kind`, `key`, `column`, `before` and `after`. `full_case` keeps the initial comparison.

## How it works

Both functions take `(frame, transform, *, key, trials=12, seed=0, shrink=32, order=None)`.

1. **Rebuild the input.** Each call gets a private copy with a fresh `RangeIndex`, like a new import. Object columns are recursively copied. If the index carries data, turn it into a column first.
2. **Vary the order.** Try reverse, moves to the front and seeded shuffles, skipping duplicates and the original order. `trials` caps the number of distinct alternatives. Set `order=[2, 0, 1]` for a single known permutation of three rows.
3. **Match by identity.** Specify unique, non-null **output** columns such as `key="invoice"` or `key=["store", "sku"]`. Repeated input keys are fine for grouping. Use a stable business key, never a row number created after reordering. Output index, row order and column order are ignored.
4. **Check repeatability.** Call each order twice. If a difference appears, interleave another replay of both orders. Changes on identical inputs are reported separately.
5. **Shrink on a match.** Try the two competing first rows, first non-null rows per column and progressively smaller block deletions. Each candidate keeps the relative order on both sides. Accept it only if a specific original difference survives repeated runs, including the same key, column, kind and before/after values for a cell. `shrink` caps candidate pairs. Set it to `0` to keep the full input.

| `report.status` | What happened |
| --- | --- |
| `passed` | All comparisons agreed by key. `report.order_only` counts permutations that only moved the output rows. |
| `changed` | Two orders repeatedly produced different aligned results. Inspect `report.case`. |
| `unstable` | The same input gave different outcomes. Check randomness, shared state and external reads. |
| `invalid` | The input could not be copied or the output could not be aligned or compared safely. |
| `error` | The callback raised a repeatable exception. Inspect `report.detail` and the failing input positions. |

`report.ok` is true only for `passed`. Bad arguments, including fewer than two input rows or a malformed permutation, raise immediately.

### When the key itself changes

Alignment and shrinking require the same scalar **type and value for every key component**. If one run returns `id=True` and another returns `id=1`, the report shows a lost key and an added key. Comparing their quantities would mix two identities. This rule also distinguishes a Python `int` from a NumPy `int64`. If both `True` and `1` occur as keys in a single output, the check rejects that ambiguous output as `invalid`.

## Scope and privacy

- Use ordinary DataFrames with unique, flat string column names and scalar output cells. Return the key in the DataFrame. For a Series, attach it to the key columns with `assign`. The checker detects gained or lost keys and columns, pandas dtype changes, missingness and differences in non-missing scalar type or exact equality. Two missing markers compare alike at cell level. There is no floating-point tolerance.
- Use small, representative fixtures and trusted, deterministic callbacks without external side effects. A passing search normally calls your step `2 + 2 * permutations` times. A difference adds two checks and up to six calls per shrink attempt. File writes, global state and references captured by your function remain under your control.
- The checker samples orders and stops at the first issue. A pass cannot prove invariance. A reduced pair need not be minimal. Finite repeats can miss intermittent behavior. Rolling windows, first-arrival rules and other sequence-dependent operations may legitimately change.
- Checks and demos run locally. There is no telemetry or automatic file export. Keys, values, warnings and exception messages can appear in test logs. Use synthetic or sanitized fixtures before sharing failures.

## Reproduce the tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```

The [workflow tests](tests/test_workflows.py) include a 1,000-row date example that reduces to positions 113 and 799, chunked CSV reads and a latest-revision selection. The [contract tests](tests/test_contract.py) cover ambiguous keys, mutable inputs, nondeterminism, sampling and failures. Tested with Python 3.14 / pandas 2.3.3 and Python 3.12 / pandas 3.1.2. Inference can vary across releases.

For comparing existing tables, see [DataComPy](https://capitalone.github.io/datacompy/pandas_usage.html). For generating arbitrary permutations in a broader property test, see [Hypothesis](https://hypothesis.readthedocs.io/en/latest/reference/strategies.html#hypothesis.strategies.permutations).

[MIT](LICENSE)
