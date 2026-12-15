# 主方法与强基线成组续训

## 后台一键启动

```bash
cd <workspace>
bash mineral_ftof/scripts/run_strong_budget.sh start
```

使用这个**新入口**，不要重跑旧run_strong_baselines.sh。无需另套nohup，可退出终端。

两Teacher×五fold×五方法，共50个既有检测头从总50轮续至100轮。主方法、BinDisc、容量匹配MLP、Energy-bounded、ImOOD同预算处理；原权重和AdamW动量/步数全部恢复，不从头重跑，不重训DINO。统一记录50、75、100，不自动选最优轮数或进入正式测试。

## 进度

```bash
bash mineral_ftof/scripts/run_strong_budget.sh follow
bash mineral_ftof/scripts/run_strong_budget.sh status
```

follow退出用Ctrl+C，不会停止后台进程。日志包含当前方法、Teacher/fold、总轮数如76/100、新增轮数完成比例和训练ETA。启动时先单测、哈希核查；之后从原第51轮开始。

## 检查与断点续跑

```bash
bash mineral_ftof/scripts/run_strong_budget.sh test
bash mineral_ftof/scripts/run_strong_budget.sh check
bash mineral_ftof/scripts/run_strong_budget.sh smoke --device cuda
bash mineral_ftof/scripts/run_strong_budget.sh verify
```

smoke只对10个头各续两轮，作技术检查，不是100轮性能。验证smoke用`verify --verify-smoke`。意外中断后在不改源码/配置的情况下重跑start，可从最后完整epoch恢复；原始50轮文件不动。缺检查点、动量、历史、哈希时失败关闭，不假装从50轮恢复。

## 输出

结果写入独立`mineral_ftof/results/strong_budget_dev_v1/`，由LATEST_RUN.json定位：

- REPORT.md、method_summary.csv：50/75/100成组结果。
- summary.csv：完整240行（含原50轮回放），不是240个独立模型。
- changes_vs_50.csv：每种方法相对自身50轮的变化。
- paired_vs_same_budget_main.csv：各方法相对同预算主方法的差值。
- budget_interactions.csv：两方随预算变化的差中差，描述性而非因果结论。
- fixed_epoch50_threshold.csv：固定50轮数值阈值的诊断。
- per_class_results.csv、component_loss_trends.csv：逐类和损失分量趋势。
- 模型子目录：原50轮来源审计、完整history、latest.pt和75/100轮检查点、优化器状态、每预算阈值与逐图开发分数。

全部新产物独立保存，不覆盖旧结果。预算增加后若基线超过主方法，结果同样保留；正式比较是否追加、采用哪个预算，待结果核查后另行固定，不自动执行。
