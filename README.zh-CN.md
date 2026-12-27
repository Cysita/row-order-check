# row-order-check

[English](README.md) · [运行示例](row_order_check/__main__.py) · [真实流程测试](tests/test_workflows.py)

**把两行数据倒过来，4 月 5 日变成了 5 月 4 日。**

把你自己的 pandas 转换交给 `check_order`。它用同一批数据重排、重跑，按你指定的业务键逐项比较。一旦发现能复现的差异，就尝试删掉无关的行，留下能直接写进单测的反例。

## 先试一下

[下载 v0.1.0 源码 ZIP](https://github.com/Cysita/row-order-check/archive/refs/tags/v0.1.0.zip) 并解压，或克隆仓库。在含有 `pyproject.toml` 的目录打开终端。已有 Python 3.11+ 和 pandas `>=2.3.3,<4` 时，直接运行 `python -m row_order_check` 即可。新环境可以先用 `python -m pip install ".[test]"` 从本地安装。

```python
import pandas as pd
from row_order_check import check_order, assert_order_invariant

df = pd.DataFrame({"id": ["A", "B"], "raw": ["04/05/2026", "13/05/2026"]})

def parse(rows):
    return rows.assign(day=pd.to_datetime(rows["raw"], errors="coerce"))

report = check_order(df, parse, key="id")
print(report)
```

```text
CHANGED  reverse  |  2 rows  |  1 permutation tried
  A  [0, 1]  (source positions)
  B  [1, 0]
  id='A'  'day'  2026-04-05 -> 2026-05-04  [value]
  id='B'  'day'  NaT -> 2026-05-13  [missing]
```

pandas 可能按首个非空字符串推断整列日期格式。`04/05` 在前时，`13/05` 会被当成无效日期。换个顺序，两个日期都能解析，pandas 还会给出日月顺序警告。详见 [PDEP-4](https://pandas.pydata.org/pdeps/0004-consistent-to-datetime-parsing.html)。

如果数据源约定“日/月/年”，就显式指定格式，顺手验证业务含义。换序后始终出错的转换也可能通过检查。

```python
def parse_fixed(rows):
    return rows.assign(day=pd.to_datetime(rows["raw"], format="%d/%m/%Y"))

def test_dates():
    assert_order_invariant(df, parse_fixed, key="id")
    assert parse_fixed(df).at[0, "day"] == pd.Timestamp("2026-05-04")
```

## 倒序没问题，分块读取仍可能丢掉前导零

运行 `python -m row_order_check csv`。当 `pd.read_csv(chunksize=2)` 把 `00127` 和 `00420` 分在同一批时，前者会被读成整数 `127`。把 `K317` 挪到最前，让它与 `00127` 同批，前导零就保住了。两次拼接后的列类型都是 `object`。只看整列类型或只把四行倒序，都可能漏掉变化。

这里可以指定 `dtype={"sku": "string"}`。参见[完整示例和三行反例](README.md#where-did-the-zeros-go)。

## 结果怎么读

| `report.status` | 含义 |
| --- | --- |
| `passed` | 试过的顺序都一致。`order_only` 记录仅输出行序发生变化的次数。 |
| `changed` | 两种顺序分别能重现不同结果，查看 `report.case.changes`。 |
| `unstable` | 同一顺序重复执行就有差异，先排查随机性或共享状态。 |
| `invalid` | 输入无法复制，或输出键、列名、单元格不满足比较要求。 |
| `error` | 回调反复抛错，查看 `report.detail` 和对应的输入位置。 |

`report.ok` 仅在 `passed` 时为真。断言失败抛出 `OrderCheckError`，可从异常的 `.report` 取回结果。`report.case.inputs(df)` 用原始数据重建两份输入，`report.full_case` 保留缩减前的结果。位置从 0 开始，重放前请保持原始表不变。

## 使用边界

- 每次转换接收独立副本和新的 `RangeIndex`。原索引有业务含义时，请预先转成列。输入至少两行，输入输出都用列名唯一的扁平 DataFrame，输出单元格须为标量。
- `key` 指定输出中唯一、非空的业务键，支持 `key=["store", "sku"]`。允许原始明细有重复业务键。请勿用重排后临时生成的行号做键。
- 对齐和缩减都要求每个键分量的标量类型和值一致，包括区分 Python 的 `int` 和 NumPy 的 `int64`。如果一次输出 `id=True`，另一次输出 `id=1`，会分别报告键消失和键新增，避免跨记录比较业务值。若同一份输出里同时出现这两个单列键，仍按重复键判为 `invalid`。
- 忽略输出索引、行序、列序。检查键与列增减、列类型、缺失状态、非缺失值的类型与精确相等性。两个缺失标记在单元格层面视为相同。浮点数没有容差。
- 默认 `trials=12, seed=0, shrink=32`。可用 `order=[2, 0, 1]` 单独检查已知顺序。`shrink=0` 关闭缩减。每次缩减都重跑两边并核对原差异。有限次采样无法证明永远正确，也不保证反例全局最小。滑动窗口等任务本来就可能依赖行序。
- 使用小型脱敏样本和无外部副作用的函数。检查在本机完成，回调会执行多次。工具不会上传数据，回调本身的文件操作和网络请求仍会执行。分享日志前留意业务键、具体值、警告和异常文本。

在仓库根目录运行 `python -m pytest -q` 复验。已实测 Python 3.14 / pandas 2.3.3 和 Python 3.12 / pandas 3.1.2。
