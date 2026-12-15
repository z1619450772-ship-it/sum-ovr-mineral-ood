# P3：解释、风险与论文图表

本阶段直接读取P1/P2已锁定开发预测，不训练、不提新特征。先完成输入、指标回放与逐层重构检查，再输出完整风险表、配对区间和论文图表。

```bash
cd <workspace>
bash mineral_ftof/scripts/run_p3_explain.sh start
```

start自动后台执行，断开终端继续运行。查看进度与完成核验：

```bash
bash mineral_ftof/scripts/run_p3_explain.sh follow
bash mineral_ftof/scripts/run_p3_explain.sh status
bash mineral_ftof/scripts/run_p3_explain.sh verify
```

Ctrl+C只退出follow，后台不停止。核验来源、画图等阶段每20秒心跳；bootstrap每100次显示进度，日志包含seed/fold。完整运行采用两seed×三fold×2000次配对重采样；主要使用CPU，不需要下载或重训DINOv2。

输出位于mineral_ftof/results/submission_explain_dev_v1/<protocol_hash>/，LATEST_RUN.json定位完整结果，LATEST_SMOKE.json只是流程试跑。技术smoke只运行seed2027/fold1、100次bootstrap、每组最多1例；check对全部六seed/fold回放预测与贡献重构，不计算完整区间、不生成完整图。

目录用途：

```text
<protocol_hash>/
  protocol.json / COMPLETE.json / REPORT.md
  tables/      T1–T4原始表、全体决策、逐类风险、ID转移、分歧统计、区间与预算
  figures/     F1–F6，PDF/SVG和PNG预览；六seed/fold分别保存案例面板
  cells/seed*/fold*/
               已有逐层贡献、案例选择/审核模板、图片SHA与重构审计
```

完整表预期：48528条评价决策（包含重复ID/seed，不能视为独立样本数）、216条ID风险、12条OOD风险、216条ID转移、24条分歧统计、96条四工作点、54条FAR/AUROC/F1配对区间、78条binary F1/AUPR、42个25轮预算诊断。案例每seed/fold最多18例，实际不足组记录可用n，不重复补齐。

论文可先用F1流程、F2工作点、F3逐类风险与代价，以及F4_seed2027_fold1的一张案例面板；其他seed/fold和F5/F6可作为附图。具体期刊版式可随后调整，不改变图表数据口径。当前全部图表是开发结果，最终主表仍待P4。

case_review.csv的visible_attributes_user_review/mineralogical_interpretation_user_review留白。请把模板复制到mineral_ftof/paper/current/equal_uniform_closure/reviews/等单独目录后填写；不要直接改已COMPLETE锁定的原模板或图表。没有导师人工审阅时，不能称已完成地学解释质量验证。

精确分解解释固定专家的logit，不能证明图像区域、解理、化学成分的因果作用。完整分歧/风险用全部预测，seed2027案例来自预定稀疏贡献池，案例分布不代表总体。固定模型区间与两个微调seed的SD分开，文件名组不保证物理标本独立。

预算诊断若显示末段仍下降，下一步为固定成组25/50轮敏感性；会同时延长主方法与受影响对照，不只给主方法加轮。这阶段没有自动启动训练或最终测试。

规则见[固定方案](../../specs/submission_closure_v2/P3_EXPLANATION.md)，实际已执行检查见[SELF_CHECK.md](SELF_CHECK.md)。
