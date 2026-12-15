# 25/50 轮预算验证

`run_budget_validation.sh` 是当前计划中 P4 前的开发集验证脚本。它复用已经锁定的 P1/P2 开发特征缓存，不重新提取 DINOv2 特征，也不读取正式 Threshold-ID、Test-ID、Test-OOD 或 v24。

默认全量运行比较三种同一 12 层等权表示上的头训练方式：

- `equal_idonly`：仅 OvR ID 损失；
- `equal_sum`：ID 损失 + Sum-OvR 绝对项；
- `equal_uniform`：当前主方法，ID 损失 + Sum-OvR 绝对项 + 等权相对项。

每种方法从相同初始化连续训练 50 轮，并保存第 25、50 轮检查点。每个检查点只在 `dev_threshold` ID 上拟合 95% 经验阈值，再在 `dev_id`/`dev_ood` 上计算指标。输出 `summary.csv` 是逐 seed/fold 结果，`budget_summary.csv` 是六个 seed-fold 单元的均值和样本标准差。

先做技术检查：

```bash
bash mineral_ftof/scripts/run_budget_validation.sh --smoke
```

确认无误后运行全量开发验证：

```bash
mkdir -p mineral_ftof/results/budget_validation_v1
nohup bash mineral_ftof/scripts/run_budget_validation.sh > mineral_ftof/results/budget_validation_v1/run.log 2>&1 &
echo $!
```

实时查看：

```bash
tail -f mineral_ftof/results/budget_validation_v1/run.log
bash mineral_ftof/scripts/run_budget_validation.sh --status
```

本轮结束后先阅读 `REPORT.md`、`budget_summary.csv` 和 `decision.json`。只有在 25/50 预算差异稳定且 ID/尾类接受率没有不可接受下降时，才进入一次性的正式冻结评估。
