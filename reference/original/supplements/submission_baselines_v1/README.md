# P2-A：两种子经典基线与匹配OE对照

日期：2026-10-14（北京时间）。P1两种子消融已完成，本入口执行[ACTION_PLAN](../../../ACTION_PLAN.md)第7节的第一部分；[固定方案](../../specs/submission_closure_v2/P2A_BASELINES.md)。

## 本轮解决什么

检查固定等权多层+sum_uniform主候选是否在同一开发协议下超过预先列出的经典基线，并补辅助曝光匹配的softmax-OE，避免只拿未见辅助矿物的ID-only方法作比较。不是寻找新模块或重新优化主候选。

两个Teacher/LoRA微调种子2027、3407；同一DINOv2预训练底座及开发图像；头样本流固定3407。三fold共享ID，不当独立总体样本。

## 哪些训练、哪些复用

- 六种经典基线：MSP、MaxLogit、Energy(T=1)、全bank kNN-50、末层LedoitWolf-Mahalanobis、ViM-D512。后面三种只用Train-ID拟合统计/记忆库，不训练骨干。
- 复用两种子已锁定的equal_uniform和last_uniform。
- seed2027的末层/等权OE三fold已经完成，复用六个旧头及旧分数，不重训。
- seed3407仅新训三fold×末层/等权OE，共6个768→36小头；每头25轮、8,875步、batch_ID/Aux256、AdamW lr0.001、weight_decay0.01、FP32。
- OE沿用加权ID CE+0.5均匀softmax CE；各fold只见未留出的8个辅助矿物类别；初始化、ID/辅助流和预算与OvR配对。
- OE-MSP为预定主要分数，Energy为补充；固定Teacher分类和原生OE分类均公开。只是冻结特征OE适配，不是端到端原论文完整复现；相同曝光和预算也不等于两类目标的梯度强度相同或都已最优收敛。

训练ID90,770；dev_threshold2,784、dev_id2,914；三fold训练辅助数11,543/18,346/19,056，留出评价OOD数9,946/3,143/2,433。数据由P1完整来源校验，阈值只在dev_threshold的ID经验95%覆盖拟合，无总体/逐类保证。

## 后台一键启动

```bash
cd <workspace>
bash mineral_ftof/scripts/run_p2_baselines.sh start
```

start已经包含setsid/nohup，终端断开后继续运行，不必再套nohup。启动时先执行20项数值/训练/恢复检查和来源审计；随后拟合两个种子的统计基线、复用旧结果、训练6个缺失OE小头。不会自动进入最终训练或最终测试。

实时查看：

```bash
bash mineral_ftof/scripts/run_p2_baselines.sh follow
```

训练阶段逐轮显示seed、fold、方法、loss、累计完成/150轮、百分比和训练ETA；缓存加载、统计拟合、查询和条件区间步骤有心跳。kNN显示query_done/query_total及memory_rows。训练ETA不包含全部统计和收尾审计；Ctrl+C只退出日志查看。

状态、完成核验：

```bash
bash mineral_ftof/scripts/run_p2_baselines.sh status
bash mineral_ftof/scripts/run_p2_baselines.sh verify
```

status区分LATEST_SMOKE和LATEST_RUN，只有完整运行的COMPLETE才是这轮性能矩阵完成证据。verify只校验协议/源码/产物，不训练。FAILED.json不能忽略；PID存在不等于任务完成。

其他模式：

```bash
bash mineral_ftof/scripts/run_p2_baselines.sh test
bash mineral_ftof/scripts/run_p2_baselines.sh check  # 完整开发/旧OE与经典分数回放，不新训练或拟合统计
bash mineral_ftof/scripts/run_p2_baselines.sh smoke  # 760个技术样本，新6头各1轮
bash mineral_ftof/scripts/run_p2_baselines.sh run    # 同一固定完整矩阵，前台
```

中断后再次start恢复epoch/optimizer，并复用已完成、哈希核验的统计分数缓存。协议或输入改变时不允许冒充同一运行；同协议已完成则核验跳过。工作锁防止该入口并发运行，但不锁住其他旧实验入口，请不要同时启动旧训练。

## 实现差异必须披露

1. kNN不是预测类分支：所有90,770张Train-ID全记忆库，固定k50，归一化后的第50邻居负平方L2距离；不弱化为很小的随机bank。归一化FP64再转FP32，距离FP32，CPU/GPU取前8个查询作全bank数值核验。
2. Mahalanobis是末层共享类内协方差LedoitWolf适配，无输入扰动/多层组合；不称原论文全部流程复现。保存收缩量、条件数和模型。
3. ViM保持D512，用实际对应seed末层Teacher的W、b及原末层特征，不错误拼接融合特征。pseudo-origin、二阶矩、残差和alpha按作者规则；FP64拟合/评分。退化时停止记录，不静默换维数或分数。
4. 比较表分ID-only与辅助曝光组，OE同时报固定Teacher和原生分类。原生分类对照属于系统比较，不用固定Teacher的ID转移表冒充其分类变化。
5. 旧概率分数数值核验绝对容差3e-6；MaxLogit/Energy是原始logit单位，容差3e-6绝对+1e-6相对，兼容FP32批形状舍入。旧分数作为主值、样本/预测严格匹配，完整旧指标仍1e-12回放，不修改旧阈值。

核对来源：[Deep kNN论文](https://proceedings.mlr.press/v162/sun22d.html)及[官方评分代码](https://github.com/deeplearning-wisc/knn-ood/blob/master/run_imagenet.py)、[ViM论文](https://arxiv.org/abs/2203.10807)及[官方benchmark](https://github.com/haoqiwang/vim/blob/master/benchmark.py)、[Mahalanobis论文](https://arxiv.org/abs/1807.03888)、[OE论文](https://arxiv.org/abs/1812.04606)。固定k50、协方差收缩、冻结特征OE及矿物角色属于披露的任务适配。

## 结果与阅读顺序

结果：mineral_ftof/results/submission_baselines_dev_v1/<protocol_hash>/。
日志：mineral_ftof/logs/submission_baselines_dev_v1/。

1. COMPLETE.json、decision.json：状态和结论边界。
2. REPORT.md、summary.csv：六个seed/fold单元×16行=96行完整表。
3. main_comparison.csv：6经典+末层OvR+完整候选+2个固定Teacher OE-MSP，60行。
4. comparison_effects.csv：equal_uniform−reference，90行；two_seed_summary.csv：逐fold/方法两种子均值/sample SD，48行；two_seed_effect_summary.csv：种子内配对再汇总，45行。
5. 每fold conditional_far_ci.json：预定9对照共54项、每项2,000次文件名组条件bootstrap，reference−candidate正号表示候选FAR更好。固定模型/阈值、不含多重校正，也不证明标本独立。
6. paired_budget_audit.json、initialization.json、data_audit.json、id_transitions/及每方法metrics/threshold/dev_scores。
7. statistics/seed*/：紧凑Maha/ViM模型、ID拟合说明、kNN数值审计、允许开发查询池的分数缓存及内部完成哈希。

无论结果是否获胜都保留，不用“超过多数”自动晋级；历史ID/尾类保护失败不抹去。本轮不读正式Threshold-ID/Test-ID/Test-OOD/v24，不重训骨干、不读图像、不写新完整特征bank、不下载权重、不清理历史文件。

## 技术smoke与后续边界

技术smoke预定每ID类16张训练样本，约576 Train-ID+40辅助+144校准=760；增加技术bank是为支撑不变的ViM D512，不是新的性能划分。每新头1轮/18步，旧头仍25轮，不比较性能、不生成正式两种子主表。

P2-A完整结果尚未产生。下一步先审阅公平基线/各seed和ID代价，再交付P2-B矿物领域ResNet+OCSVM同协议对照。旧领域不同范围数字不会直接拼表；P4最终评价也不会被本脚本自动启动。

## 模块

- p2_inputs.py：两种子锁定来源、开发白名单、技术选样与划分/拟合身份。
- posthoc.py：global kNN、收缩Maha、ViM拟合与分数。
- p2_oe.py：新6个匹配OE头的训练/恢复，损失复用已锁定实现。
- run_p2.py：旧回放、统计缓存、评价、配对输出、进度与完成校验。
- test_p2.py：20项数值、角色、恢复、流/预算和统计检查。
- SELF_CHECK.md：实际完成的自检与失败修订记录，不作为指标提升证明。
