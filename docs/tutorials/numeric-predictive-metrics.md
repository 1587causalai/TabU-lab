# 数值预测指标

统一实现位于 `tabu_lab.evaluation.predictive_gains`。新评测默认计算 R² 和 S_log；S_asinh 显式开启。三者均越大越好，增益的零点是共享 Support 中位数基线。

```python
from tabu_lab.evaluation.predictive_gains import evaluate_numeric

metrics = evaluate_numeric(support_y, query_y, predictions)
metrics_with_candidate = evaluate_numeric(
    support_y, query_y, predictions, include_asinh=True, scale_floor=1e-12
)
```

输入为一维原始数值数组，预测已经解码到原始单位。可传共同的非负 Query `weights`。非有限值、错位或空数组直接报错，不通过删行改变覆盖范围。结果包含 `r2`、`s_log`、可选 `s_asinh`，各自的状态，以及增益的模型损失、基线损失、未归一化损失差和共享参考参数。

Support 决定 midpoint median 与 raw MAD，尺度取 `max(MAD, scale_floor)`，没有 MeanAD fallback。默认 floor 明确为原目标单位的 `1e-12`；更改单位时须同步换算，具体任务也可在比较前声明其他值。floor 激活情况写入 `reference.floor_active`。它只调整残差尺度，不加到分母。零基线损失返回 `null` 和 `zero_baseline_loss`；常数 Query 的 R² 返回 `null` 和 `constant_query_target`。这与某些库强制将常数目标 R² 填为零或一的行为不同。

S_log 使用 `log(1 + ((y-p)/s)^2)`，S_asinh 使用 `asinh(((y-p)/s)^2)`。两者都以共享中位数预测的对应损失归一化，稳定地在对数域计算。asinh 是评分候选，与模型的数值编码或训练目标分开。

## 命令行离线复算

安装 `tabu-lab` 后，可直接对保存有 `support_y`、`query_y`、`predictions`（及可选 `weights`）的 `.npz` 归档执行确定性离线评分：

```bash
tabu-lab evaluate numeric --input predictions.npz --include-asinh --scale-floor 1e-12
```

若传入 `--output metrics.json`，命令以排他模式写入带输入文件 `SHA-256` 摘要的 JSON 回执（拒绝静默覆盖已有结果文件）。

这是主仓库原生实现，安装时不依赖外部论文目录。历史实验的冻结评分记录保持原口径，不将旧 raw-MAD 或 MeanAD 结果直接重命名为此协议。
