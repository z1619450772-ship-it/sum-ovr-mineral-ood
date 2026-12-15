# 预最终开发补充包

该入口一次性完成两个不依赖重新训练的任务：

1. 在 12 层等权融合特征上拟合/评估 kNN-50 和 Ledoit-Wolf Mahalanobis；
2. 对已完成的 `equal_uniform`-50 头计算最大专家分数与 Teacher-aligned 专家分数。

所有拟合只用 Train-ID，阈值只用各方法自己的 `dev_threshold` ID 95% 经验覆盖；不会读取正式 Test-ID、Test-OOD、v24，也不会修改主方法。

先做 smoke：

```bash
bash mineral_ftof/scripts/run_pre_final_bundle.sh --smoke
```

正式后台运行：

```bash
mkdir -p mineral_ftof/results/pre_final_bundle_v1
nohup bash mineral_ftof/scripts/run_pre_final_bundle.sh \
  > mineral_ftof/results/pre_final_bundle_v1/run.log 2>&1 < /dev/null &
echo $!
```

查看进度：

```bash
tail -f mineral_ftof/results/pre_final_bundle_v1/run.log
bash mineral_ftof/scripts/run_pre_final_bundle.sh --status
```

完成后查看 `summary_aggregate.csv`、`REPORT.md` 和 `decision.json`。层数 Last-1/3/6/9/12 不在本入口执行，因为当前两个 Teacher seed 的逐层缓存密度不一致。
