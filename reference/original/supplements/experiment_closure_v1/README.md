# 开发闭环补实验：一键批量入口

从项目根目录执行：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_experiment_closure.sh start
```

启动后可断开终端；默认第一张可见GPU。无需另行启动run_weight_sensitivity.sh，本批已包含它，避免重复/并发抢占。76个新增头都是冻结特征上的阶段B开发训练，不是DINOv2正式全模型训练，也不是最终测试。

```bash
bash mineral_ftof/scripts/run_experiment_closure.sh follow
bash mineral_ftof/scripts/run_experiment_closure.sh status
bash mineral_ftof/scripts/run_experiment_closure.sh verify
```

follow中的Ctrl+C只退出看日志。日志显示阶段、Teacher/fold/方法、epoch、batch和训练ETA；哈希/统计拟合有心跳。ETA不含后续缓存核验、评价和统计，未完成技术计时前不承诺固定时长。

前台与诊断：`run`前台全批，`check`只核验输入，`test`数学/隔离/恢复测试，`smoke`小样本2轮技术验证，`replay`完整旧头回放。check/smoke支持`--device cpu`；full/replay用CUDA。重新start会恢复相同协议已保存epoch并验证跳过已完成整批；不要在续跑时改源码/SPEC。

## 本批内容

1. 原三折补齐50轮uniform-only、末层absolute-only、末层完整损失：18头。
2. 原元数据规则剩余两组未知留出，四个受控方法、双Teacher：16头。
3. 近期归一化Mahalanobis-LW适配：4次Train-ID统计拟合、五折评价。
4. 原权重敏感性完整矩阵：42头，复用已完成中心。
5. 逐类风险、固定工作点、全数据角色logit行为及原始预测导出。

某独立阶段失败会保留FAILED和日志，继续另一阶段；总状态为failed而不是完成。重跑会恢复失败阶段，并核验跳过已完成阶段。

## 结果位置

- 总进度：`logs/experiment_closure_bundle_v1/LATEST_BUNDLE.json`指向state.json、分阶段日志和REPORT.md。
- 新消融/覆盖/距离：`results/experiment_closure_dev_v1/LATEST_RUN.json`，应88行。
- 权重：`results/weight_sensitivity_dev_v1/LATEST_RUN.json`，应78行。
- smoke/replay使用不同指针；其指标不作为新性能结论。

新结果目录中的`summary.csv`为逐单元指标；`summary_by_scope.csv`分历史三折/新增两折；`summary_by_teacher.csv`分骨干种子；`paired_deltas.csv`为相对主线差值；`per_class_risk.csv`、`operating_curves.csv`、`logit_mechanisms.csv`分别支持风险、覆盖与组件解释。每头有checkpoint、history及dev_scores.npz；全部不可变产物锁在COMPLETE中。

`ablation_effects.csv`按相同表示/相同损失拆解组件作用，`representation_loss_interaction.csv`输出描述性差中差；它们不是自动显著性检验。`all_folds_descriptive.csv`合并共同方法的五折描述，仍不是独立十次训练或新来源泛化。

完整设计和结论边界见[SPEC.md](SPEC.md)。这是开发证据补充，不自动进入正式测试；数据近重复、本体、标本与图片许可仍需另行审核。
