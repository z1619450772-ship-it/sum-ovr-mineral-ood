# 50轮公平 OE 对照验证

本入口只读取开发角色，训练 `last_oe050` 与 `equal_oe050` 各 50 轮，并回放已完成的 `equal_uniform` 50 轮结果。OE 同时报告 MSP 与 Energy，避免在正式测试集上择分数。

先做 smoke：

```bash
bash mineral_ftof/scripts/run_oe_budget_validation.sh --smoke
```

正式后台运行：

```bash
mkdir -p mineral_ftof/results/oe_budget_validation_v1
nohup bash mineral_ftof/scripts/run_oe_budget_validation.sh \
  > mineral_ftof/results/oe_budget_validation_v1/run.log 2>&1 < /dev/null &
echo $!
```

查看进度：

```bash
tail -f mineral_ftof/results/oe_budget_validation_v1/run.log
bash mineral_ftof/scripts/run_oe_budget_validation.sh --status
```

完成后先检查 `matched_summary.csv` 和 `decision.json`，通过后再进入一次性正式冻结评估。
