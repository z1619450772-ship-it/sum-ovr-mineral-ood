# 使用方法

在`<workspace>`运行。一键后台完成8个固定50轮小头及42条件正式补充比较：

```bash
bash mineral_ftof/scripts/run_strong_final.sh start --allow-final-append
bash mineral_ftof/scripts/run_strong_final.sh follow
```

`follow`按Ctrl+C只退出看日志，不停止后台训练。另开终端可用`status`，日志有head/seed/epoch/总进度和训练阶段ETA；核验/校准/汇总有心跳。ETA不包括全部输入核验与统计时间。

默认`start`不带授权参数只训练，不访问正式特征或分数。训练后可单独执行：

```bash
bash mineral_ftof/scripts/run_strong_final.sh append --allow-final-append
```

或者重用一键后台命令，会核验并跳过已完成训练。同一次实验须保持代码、输入和`--device`一致。脚本默认`cuda`；首次若使用`--device cuda:0`，恢复和分步追加也保持相同。

核验与技术检查：

```bash
bash mineral_ftof/scripts/run_strong_final.sh test
bash mineral_ftof/scripts/run_strong_final.sh check
bash mineral_ftof/scripts/run_strong_final.sh smoke
bash mineral_ftof/scripts/run_strong_final.sh verify --verify-smoke
bash mineral_ftof/scripts/run_strong_final.sh verify --train-only
bash mineral_ftof/scripts/run_strong_final.sh verify
```

前三项不启动完整实验；smoke只训练4个开发小头各2轮，数字不能用于论文。用户长实验由用户启动，不由交付前自检代跑。

主要输出：

- `results/strong_final_train_v1/<hash>/MODEL_LOCK.json`：8个新增模型及固定训练身份。
- `results/strong_final_append_v1/<hash>/REPORT.md`：三场景新旧对照概览。
- `combined_per_seed_metrics.csv`：原114行＋新42行，合计156条件。
- `combined_summary.csv`：两Teacher描述均值/SD，原领域对照单seed明确保留。
- `tables/strong_primary_original.csv`：写正文时重点对照底表；`tables/all_original.csv`保留完整表。
- `new_per_class_metrics.csv`：逐类FAR/接受/正确接受及计数区间。
- `paired_effects_vs_original_main.csv`、`conditional_far_ci.json`：与原主方法的配对差值及条件区间。
- `THRESHOLDS_LOCK.json`、`APPEND_AUTHORIZATION.json`、`READ_ONLY_FORMAL_ARTIFACTS.json`：阈值/访问/原件未改核验记录。

这次不再搜索新模块，也不重跑100头开发和50个预算续训头。不会恢复37类Softmax离群类实验，不会根据正式结果自动更新主模型或论文。
