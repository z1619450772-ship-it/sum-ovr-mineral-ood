# 强基线开发实验

目的：补充真正使用辅助监督、绝对水平约束及长尾校正的竞争方法，不只比较ID-only后处理。完整定义和适配边界见同目录SPEC.md。

## 一键后台运行

```bash
cd <workspace>
bash mineral_ftof/scripts/run_strong_baselines.sh start
```

默认使用当前可见的第一张GPU。无需另套nohup，退出终端不影响训练。脚本先单测和核查旧输入，然后运行两Teacher×五fold×10头＝100个50轮小头，并输出260条开发分数条件。不是100次DINO训练。不会自动读取正式测试集或改变论文主方法。

指定GPU：

```bash
CUDA_VISIBLE_DEVICES=0 bash mineral_ftof/scripts/run_strong_baselines.sh start
```

当前可见GPU数量以服务器实际情况为准；不要假定一直有两张卡。本脚本顺序运行，避免两个进程争抢显存或重复写同一结果。

## 实时查看

```bash
bash mineral_ftof/scripts/run_strong_baselines.sh follow
bash mineral_ftof/scripts/run_strong_baselines.sh status
```

follow退出只需Ctrl+C，不会停止后台训练。日志逐轮显示方法、Teacher、fold、epoch、总训练进度和估计剩余训练时间；进度文件每15秒或每轮更新。ETA不包含全部输入审计和评价时间，前几轮波动正常。哈希核查与缓存加载也有心跳。

## 自检与恢复

```bash
bash mineral_ftof/scripts/run_strong_baselines.sh test
bash mineral_ftof/scripts/run_strong_baselines.sh check
bash mineral_ftof/scripts/run_strong_baselines.sh smoke --device cpu
bash mineral_ftof/scripts/run_strong_baselines.sh verify
```

test是合成数据公式测试；check不优化模型；smoke只有1种子×2fold、20个头各2轮，只作流程检查。verify默认核对完整运行；核对smoke用`verify --verify-smoke`。

意外中断后，在不修改源码、依赖和配置的前提下重新执行start，自动从每个头最后一个完整epoch及AdamW状态恢复。不需要删除结果，也不要修改协议或侧边SHA文件。锁阻止同入口重复启动。

## 结果位置

`mineral_ftof/results/strong_baselines_dev_v1/LATEST_RUN.json`指出当前完整运行目录。新结果与所有旧实验分离。

- REPORT.md：方法与总体结果。
- summary.csv：完整260条seed/fold/方法/评分条件。
- method_summary.csv、by_teacher.csv：描述性汇总。
- paired_deltas_vs_main.csv：每一条件相对共同主方法差值，保留正负方向。
- per_class_results.csv：逐类错误和保留情况。
- convergence_diagnostics.csv：末段损失、梯度、参数量；不自动断言收敛。
- 各方法子目录：latest.pt及优化器、history.json、各评分的metrics/阈值/dev_scores。
- protocol.json、COMPLETE.json：输入、代码及产物的哈希审计。

本批没有37类Softmax离群类别实验。独立二分类器与36类分类分支不是同一件事。

完整结果出来后，应核查新基线是否接近/超过主方法、尾类代价及优化情况。即使主方法不再第一，也不能删除强基线。正式追加评价需另定配置与范围；本入口没有该开关。
