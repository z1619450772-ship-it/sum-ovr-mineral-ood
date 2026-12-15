# OE/M14 恢复评估入口（2026-09-19）

旧运行 `results/oe_m14_v2/64c5e4594c6aedc9` 已完成8个小头和2个最终OCSVM，但在阈值阶段读取小头时，因训练history内含NumPy标量而失败。没有产生最终测试指标。**不要重新启动旧的完整训练命令，改用这里的恢复入口。**

## 一键后台运行

```bash
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh start
```

实时日志：

```bash
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh follow
```

状态摘要：

```bash
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh status
```

`Ctrl+C`只结束日志查看，不停止后台评估。若进程中断，用相同`start`命令恢复；已经完整写入且通过校验的阶段会被复用。

## 执行范围

1. 运行原18项测试及新增8项checkpoint回归测试。
2. 核验原协议、34个来源产物、原锁定源码、数据清单及输入缓存。
3. 对来源哈希锁定的8个小头，仍使用`weights_only=True`，仅在局部读取时允许指定的NumPy数值类型；把元数据转换为普通Python数值。
4. 在新目录保存转换后的副本，确认默认安全加载成功、参数字节摘要及训练history一致。原模型、源文件、日志和协议不改。
5. 两个OCSVM模型直接逐字节复制，不重新选参、不重新拟合；参数中的原训练token保留，恢复血缘记录另存。
6. 只用原Threshold-ID拟合所有阈值，锁定后才继续v23/v24评分和指标汇总。

**没有任何小头训练、骨干训练或OCSVM重拟合调用。** 新目录标识用于记录恢复修复，不能当成新训练seed或新独立盲测。

输出：`mineral_ftof/results/oe_m14_recovery_v1/<恢复协议哈希>/`。

- `REPORT.md`：预定对照和配对区间。
- `comparison_summary.csv`、`results_by_seed.csv`、`per_ood_class.csv`：论文分析与绘图数据。
- `RECOVERY_AUDIT.json`：原文件哈希、转换后哈希、参数一致性和来源记录。
- `RECOVERY_NOTE.md`：恢复过程说明。
- `COMPLETE.json`：整个评估完成的标志；没有这个文件不能称全部完成。

日志：`logs/oe_m14_recovery_v1/`；当前结果目录指针：`results/oe_m14_recovery_v1/LATEST_RUN.json`。

## 可选检查

```bash
# 只读检查真实checkpoint；不创建结果目录，不拟合阈值，不访问测试数据
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh check

# 前台执行同一恢复评估
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh run

# 只转换副本并拟合、锁定阈值；暂不评估测试数据（前台）
bash <workspace>/mineral_ftof/scripts/resume_oe_m14_evaluation.sh threshold
```

## 交付时已完成的自检

26项测试通过；8个真实训练checkpoint的完整history转换、安全保存—读取及参数一致性检查通过；原源码和来源产物完整性通过。
回归测试包含真实`fit_head`函数在合成数据上生成的history，覆盖上一次遗漏的序列化路径；不是只保存裸模型权重。

交付时只运行了`check`，**没有替用户启动实际恢复评估，没有新的FAR/AUROC/F1结论**。剩余耗时主要来自ResNet阈值/测试图像前向和OCSVM预测，日志会显示批次进度，不以未实测的固定时间作保证。
