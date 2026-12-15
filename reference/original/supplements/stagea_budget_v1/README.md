# 阶段A预算验证：已完成，保留历史8轮路线

2026-11-17完整结果已完成并审阅：`results/stagea_budget_dev_v1/971e43061d111a93`，4个新Teacher、48头、60行评分，3282项锁定产物核验通过。16轮改善部分分类指标，但未稳定改善主方法拒识；继续历史8轮Teacher的开发闭环，不自动替换为新8/16轮。下一步用户运行`bash mineral_ftof/scripts/run_experiment_closure.sh start`。详见[预算审阅](../../docs/current/STAGEA_BUDGET_REVIEW_20261117.md)。以下为入口原始用法和历史交付说明，无需重复启动本批。

## 本入口用法（本批已完成，无需重复）

该入口仅执行阶段A预算验证，本身不启动76头批次。原启动命令为：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_stagea_budget.sh start
```

先单测和输入核验，再从同一DINOv2预训练初始化配对微调8/16轮、两个种子，随后各自提取紧凑开发特征并运行四组固定50轮检测头。共4个Teacher（48个Stage-A epoch）＋48个小头，不是全参数重训DINO；不自动展开76头，不正式测试。

```bash
bash mineral_ftof/scripts/run_stagea_budget.sh follow
bash mineral_ftof/scripts/run_stagea_budget.sh status
bash mineral_ftof/scripts/run_stagea_budget.sh verify
```

start后台运行，可断开终端；follow的Ctrl+C只退出查看。日志按Teacher seed/预算/epoch/batch显示，先看当前Teacher训练ETA；它不包括后面的其他Teacher、特征提取和检测头。该批明显比仅缓存小头更久，不沿用此前76头的3—4小时估计。未测完整图像epoch前不承诺固定总时长。

支持`test`（CPU合成）、`check --device cpu`（真实输入只读）、`smoke`（真实GPU少量图像）、`run`（前台完整）。默认workers4、特征batch64，可用--workers/--extract-batch调整，但这些选项进入协议身份，续跑不要更改。相同命令恢复已保存epoch；已完成Teacher和特征分片校验复用，原模型/结果不覆盖。

结果指针`results/stagea_budget_dev_v1/LATEST_RUN.json`；技术试跑为LATEST_SMOKE.json。先看REPORT.md、stageA_summary.csv、paired_budget_deltas.csv，再决定8轮或16轮；程序不会自己选择最优预算或启动正式评价。

历史8轮与新8轮的增强流实现不同，主比较是本批配对8/16；详情和限制见[SPEC.md](SPEC.md)。不使用OE训练第一阶段，不使用Aux15/20，不替代数据来源/本体/标本审计。

交付时的技术自检见[SELF_CHECK.md](SELF_CHECK.md)：11项单测、真实GPU技术训练/重提取、116项产物核验和已完成复用均通过。该文档保留历史交付状态；目前完整预算结果已产生，以上方2026-11-17状态为准。
