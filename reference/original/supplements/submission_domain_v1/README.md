# P2-B：矿物领域开发对比

本轮落实ACTION_PLAN第7.4节。复用已有ID-only ResNet50，在与P2-A相同的开发三折比较矿物论文浅层mean-abs+OCSVM、ResNet MSP/Energy，以及已完成的两种子equal_uniform。

在项目根目录运行：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_p2_domain.sh start
```

start用setsid/nohup后台执行，断开终端继续运行，不必再套nohup。自动先跑10项单元测试，再核验输入哈希、提取21,489张允许的Train-Aux图像特征、进行16次预定OCSVM拟合与开发评价。没有神经网络反向传播，不需下载权重。源码/spec变更会产生新的输出哈希，运行期间不要修改这些文件。

```bash
bash mineral_ftof/scripts/run_p2_domain.sh follow  # 实时日志；Ctrl+C只退出查看
bash mineral_ftof/scripts/run_p2_domain.sh status  # 阶段、样本数、fold和PID
bash mineral_ftof/scripts/run_p2_domain.sh verify  # 完成后核验产物/源码
```

日志：mineral_ftof/logs/submission_domain_dev_v1/。结果：mineral_ftof/results/submission_domain_dev_v1/，LATEST_RUN.json指向完整运行；LATEST_SMOKE.json仅指技术抽样试跑。

拟合期间每20秒心跳；特征阶段显示样本数、分片、百分比及阶段ETA。OCSVM内部没有可靠逐迭代进度，不伪造总ETA；核验输入可能先花一两分钟。

额外模式：test只运行测试；check核验完整输入并做16图缓存复现；smoke用288张bank、144张Calibration-ID、40张Aux走完整三fold技术流程；run在前台完成完整开发矩阵。重复start会验证并复用同协议已完成运行；中断后已完成的分片、拟合和内部选择分数可恢复。

结果阅读顺序：COMPLETE.json → REPORT.md → main_comparison.csv（15行）→ summary.csv（18行含字面式）→ native_workpoints.csv（6行零阈值）→ comparison_effects.csv（24行系统差值）→ 每fold/nested_fit/selection.json及score_diagnostics.json。零ID接受时accepted_id_error保留null。

领域主基线是m14_nested，字面gamma2048版是补充。标准化后两种gamma政策可能相同；本轮不声称4个不同带宽。ResNet只有1训练种子；DINO两种子是既有结果回放。跨骨干优势不能归因到单一模块。完整运行结束后审阅正负结果，再推进P3解释材料与P4冻结；当前主方法最终确认状态仍为false。

依据、数据角色、超参数与披露见[固定方案](../../specs/submission_closure_v2/P2B_MINERAL_DOMAIN.md)，实际自检见[SELF_CHECK.md](SELF_CHECK.md)。
