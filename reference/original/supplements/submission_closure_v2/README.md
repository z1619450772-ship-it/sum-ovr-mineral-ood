# P1第一步运行说明：seed2027辅助损失消融

日期：2026-10-14。依据根目录[ACTION_PLAN.md](../../../ACTION_PLAN.md)第6节，固定等权多层研究主线，补齐同OvR结构的2×2辅助损失矩阵。

## 这轮运行什么

- 冻结既有Teacher/LoRA seed2027，头样本流3407。
- 三个开发折各训练equal_idonly、equal_uniform_only，共6个线性头。
- 每头25轮、batch256、8,875步；AdamW lr0.001、weight_decay0.01。
- 复用已完成equal_sum、equal_uniform和末层last_uniform，不重复训练。
- 不读取正式Threshold-ID/Test-ID/Test-OOD/v24，不提取新图像特征，不训练大骨干。
- 无辅助组不转移/前向辅助特征；辅助索引只作匹配审计。训练后允许计算辅助分布诊断，不能误称训练曝光。

uniform-only保留OvR ID损失，只去掉全类绝对负项；不是原softmax-CE OE。完整和对照均使用最大sigmoid检测、冻结末层Teacher分类、dev_threshold独立ID分位数阈值。

## 后台启动

从项目根目录执行：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_p1_loss.sh start
```

启动器会脱离当前终端运行，先执行10项数值/恢复检查和真实来源审计，再按固定矩阵训练。终端断开不终止后台任务。不要同时用nohup再包装start，以免混淆日志入口。

实时进度：

```bash
bash mineral_ftof/scripts/run_p1_loss.sh follow
```

每轮输出fold、arm、epoch、累计完成/总轮数、loss、ID/aux loss、训练ETA；加载缓存和统计步骤有心跳。完整训练总150轮。Ctrl+C只结束tail日志查看。

状态与完成核验：

```bash
bash mineral_ftof/scripts/run_p1_loss.sh status
bash mineral_ftof/scripts/run_p1_loss.sh verify
```

status同时区分LATEST_SMOKE与LATEST_RUN，完整运行的COMPLETE才是这轮训练完成证据。verify在完成后检查协议身份、源码和全部产物；未完成时会报未完成，不会训练。

## 其他模式

```bash
bash mineral_ftof/scripts/run_p1_loss.sh test   # 数值、预算、断点、无辅助依赖检查
bash mineral_ftof/scripts/run_p1_loss.sh check  # 输入来源预检，不训练
bash mineral_ftof/scripts/run_p1_loss.sh smoke  # 三折六头各1轮，技术检查
bash mineral_ftof/scripts/run_p1_loss.sh run    # 前台执行固定完整矩阵
```

smoke使用预定328个开发样本，旧父头仍为25轮；其指标仅检查流程，禁止作效果比较。check/smoke/run与后台完整运行共享worker锁，避免同一轮并发写入。

中断后再次start恢复epoch与optimizer。运行源码、输入和协议变化会拒绝同目录恢复；完整同协议已完成则校验并跳过。错误写入FAILED.json，不能只凭PID存在判定训练正常。

## 结果目录与阅读顺序

结果：mineral_ftof/results/submission_loss_dev_v2/<protocol_hash>/。
日志：mineral_ftof/logs/submission_loss_dev_v2/。

1. COMPLETE.json、decision.json：完整/技术状态和待完成证据。
2. REPORT.md、summary.csv：三fold×五方法=15行，含训练信息。
3. ablation_effects.csv：三fold×六预定对比=18行，candidate−reference。
4. loss_interactions.csv：3行描述性f11−f10−f01+f00，不是因果协同检验。
5. 每fold的conditional_far_ci.json：2,000次条件bootstrap，reference−candidate，正号代表candidate更好。
6. paired_budget_audit.json、data_audit.json、各方法logit_diagnostics.json、id_transitions/。
7. 新头history.json/latest.pt与分数缓存；旧头provenance.json证明来源和分数回放。

这轮不以“完整方法必须获胜”为完成条件，不隐藏去绝对或无辅助更优的结果，不抹去旧ID/尾类保护失败。完成后先分析条件效果和误拒，再按既定计划准备第二LoRA种子；不会自动扩展到正式最终评价。

## 模块与文献

- loss_inputs.py：白名单缓存和父实验来源验证。
- loss_method.py：四种损失定义；新训两臂、同流与恢复。
- run_loss.py：回放、评价、条件统计、进度、完成锁。
- test_loss.py：数值与实际训练语义检查。
- ../../specs/submission_closure_v2/P1_LOSS_SEED2027.md：执行前方案，哈希写入协议。

损失继承OVANet式OvR和OE均匀目标的项目适配，参见[OVANet](https://arxiv.org/abs/2104.03344)、[Outlier Exposure](https://arxiv.org/abs/1812.04606)。本轮增加受控消融，不宣称发明新的基础损失。
