# Last-1/3/6/9/12 层消融

该实验固定 Teacher/LoRA seed3407，使用完整逐层缓存；每个层数训练两个 head sample seed（2027、3407），三折、统一 `sum_uniform`、统一50轮预算。层数定义为最后 N 个 block 的等权平均，并恢复每张图片的末层特征范数。

由于 seed2027 的 Train-ID 没有保存完整逐层缓存，本实验明确是“单一 Teacher/LoRA seed 的表示敏感性”，不作为双 backbone 独立确认，也不自动修改最终主方法。

先做 smoke：

```bash
bash mineral_ftof/scripts/run_layer_ablation.sh --smoke
```

确认后后台运行：

```bash
mkdir -p mineral_ftof/results/layer_ablation_v1
nohup bash mineral_ftof/scripts/run_layer_ablation.sh \
  > mineral_ftof/results/layer_ablation_v1/run.log 2>&1 < /dev/null &
echo $!
```

查看进度：

```bash
tail -f mineral_ftof/results/layer_ablation_v1/run.log
bash mineral_ftof/scripts/run_layer_ablation.sh --status
```

完成后查看 `summary_aggregate.csv`、`REPORT.md` 和 `decision.json`。
