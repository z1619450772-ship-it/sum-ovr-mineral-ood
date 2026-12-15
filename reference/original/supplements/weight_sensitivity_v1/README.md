# 第二阶段权重敏感性：第一批论文补充实验

这一步仍是开发验证，不是论文最终训练或测试。协议见[SPEC.md](SPEC.md)。不更新DINOv2、LoRA、Teacher，不新增特征缓存，不使用Aux扩展池。

## 运行

在项目根目录：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_weight_sensitivity.sh start
```

`start`后台启动，先做单元测试和输入核验，再运行42个新增50轮小头及18个历史中心回放。可断开终端；使用一张可见GPU顺序运行。若需指定其他可见GPU，在启动命令前设置`CUDA_VISIBLE_DEVICES`；默认使用第一张可见GPU。本机脚本编写时只检测到一张可见3090，不假定两张都可用。

```bash
# 实时日志；Ctrl+C只退出查看，不停止后台训练
bash mineral_ftof/scripts/run_weight_sensitivity.sh follow
# 状态和最近日志
bash mineral_ftof/scripts/run_weight_sensitivity.sh status
# 完成后的产物校验
bash mineral_ftof/scripts/run_weight_sensitivity.sh verify
```

单独预检或前台执行：

```bash
bash mineral_ftof/scripts/run_weight_sensitivity.sh test
bash mineral_ftof/scripts/run_weight_sensitivity.sh check
bash mineral_ftof/scripts/run_weight_sensitivity.sh smoke
bash mineral_ftof/scripts/run_weight_sensitivity.sh replay
bash mineral_ftof/scripts/run_weight_sensitivity.sh run
```

check/smoke支持`--device cpu`；严格回放和完整训练使用CUDA。首次缓存加载/哈希阶段会输出心跳，不要把这一阶段的低GPU利用率误判为卡死。训练日志逐epoch显示总进度与训练ETA；ETA不包含之后的缓存、评估和哈希耗时。完整运行共2100个新增head-epoch；不承诺未实测的固定完成时间。

再次使用相同命令会按协议hash进入同一目录；完成则校验后跳过，中断则恢复已完成epoch。改动冻结源码或SPEC会改变运行身份，不应为了续跑而随意编辑。不要同时启动多个相同任务；wrapper和Python都有进程锁。

## 输出

结果指针：`results/weight_sensitivity_dev_v1/LATEST_RUN.json`。技术smoke和只回放模式分别使用LATEST_SMOKE/LATEST_REPLAY，不混作完整结果。

- `summary.csv`：完整运行78条逐Teacher/fold/配置/分数记录。
- `weight_summary.csv`：描述性均值/SD，六单元不是独立六次重复。
- `teacher_summary.csv`：按独立Teacher分开。
- `paired_deltas.csv`：相对联合中心、OE中心及仅绝对中心的配对差值。
- `REPORT.md`、`decision.json`：结果与范围，完成后停在人工审阅。
- 各配置`history.json`：训练目标和辅助logit梯度诊断；不是参数梯度匹配证明。
- 各配置`dev_scores.npz`：预测、分数、logit、类别、路径和文件名组，可用于后续逐类图/配对分析。
- 各历史中心`replay_audit.json`：旧checkpoint、哈希和指标回放误差。
- `protocol.json`、`COMPLETE.json`：源码/输入及新产物锁。进度文件明确不参与不可变产物锁。

旧中心已完成，不重复训练；新结果单独存放，不修改论文中的固定权重或覆盖任何旧结果。若中心点回放不一致，脚本失败关闭，应先诊断而不是放宽容差或跳过核验。

标准辅助池与开发留出协议沿用已有审计；近重复、标签本体、标本独立性、来源许可仍需并行人工审核。本脚本不能代替这些审核，也不会自动决定进入最终测试。
