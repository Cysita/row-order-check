"""Run two examples using real pandas calls and small, invented inputs."""

import argparse
import warnings
from functools import partial
from io import StringIO

import pandas as pd

from . import check_order


def parse_dates(rows, *, fmt=None):
    return rows.assign(day=pd.to_datetime(rows["raw"], format=fmt, errors="coerce"))


def read_skus(rows, *, dtype=None):
    text = StringIO(rows.to_csv(index=False))
    return pd.concat(pd.read_csv(text, chunksize=2, dtype=dtype), ignore_index=True)


def demo(title, rows, step, fix, fixed_step):
    print(f"\n{title}")
    print(rows.to_string(index=False))
    with warnings.catch_warnings(record=True) as caught:
        before = check_order(rows, step, key="id")
    print(before)
    for message in dict.fromkeys(str(w.message) for w in caught):
        print(f"  pandas warning: {message}")
    print(f"\nFix with {fix}")
    after = check_order(rows, fixed_step, key="id")
    print(after)
    if before.status != "changed" or not after.ok:
        raise SystemExit(
            "Unexpected demo outcome. Check the pandas version and warnings above."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=["dates", "csv", "all"], default="all")
    example = parser.parse_args().example
    print(f"row-order-check  |  pandas {pd.__version__}")
    if example in ("dates", "all"):
        demo(
            "Which day is 04/05?  pd.to_datetime(errors='coerce')",
            pd.DataFrame({"id": ["A", "B"], "raw": ["04/05/2026", "13/05/2026"]}),
            parse_dates,
            'format="%d/%m/%Y" for a day-first feed',
            partial(parse_dates, fmt="%d/%m/%Y"),
        )
    if example in ("csv", "all"):
        demo(
            "Where did the zeros go?  pd.read_csv(chunksize=2)",
            pd.DataFrame({"id": list("ABCD"), "sku": ["00127", "00420", "K317", "00100"]}),
            read_skus,
            'dtype={"sku": "string"}',
            partial(read_skus, dtype={"sku": "string"}),
        )


if __name__ == "__main__":
    main()
