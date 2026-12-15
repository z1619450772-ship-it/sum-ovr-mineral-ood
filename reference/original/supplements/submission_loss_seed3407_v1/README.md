# P1第二步：seed3407损失消融与两种子汇总

日期：2026-10-14（北京时间）。执行依据：[ACTION_PLAN](../../../ACTION_PLAN.md)第6节和[本轮固定方案](../../specs/submission_closure_v2/P1_LOSS_SEED3407.md)。第一种子已经完成，不重复启动第一种子脚本。

## 本轮要回答的问题

第一种子显示：全类绝对负监督贡献最大，uniform在其上进一步改善近OOD分离，但uniform单独使用不稳定，完整候选也有ID/尾类接受代价。本轮按相同矩阵、相同25轮预算补第二个真实Teacher/LoRA微调种子，检查组件效果的方向和大小是否复现。不是寻找新模块，也不以一定获胜为完成条件。

两个种子使用同一DINOv2预训练底座和相同开发图像；独立的是矿物ID微调，不是预训练或数据集。头样本流均固定3407，不能把它当成另一个骨干种子。

## 训练矩阵与数据

冻结既有ID-only Teacher/LoRA seed3407。三fold各新训equal_idonly、equal_uniform_only、equal_sum，共9个768→36仿射小头。每头25轮、batch256、8,875步、AdamW lr0.001、weight_decay0.01、FP32。equal_uniform、last_uniform复用锁定的25轮对照。

|配置|绝对负项权重|uniform权重|本轮操作|
|---|---:|---:|---|
|equal_idonly|0|0|新训练三fold；训练不转移/前向辅助特征|
|equal_uniform_only|0|0.5|新训练三fold；保留同一OvR ID目标|
|equal_sum|0.2|0|新训练三fold|
|equal_uniform|0.2|0.5|复用三fold；完整主候选|
|last_uniform|0.2|0.5|复用三fold；末层表示控制|

|开发折|留出辅助矿物类|训练ID|实际训练辅助|阈值ID|评价ID|评价OOD|
|---|---|---:|---:|---:|---:|---:|
|fold1|Barite / Molybdenite|90,770|11,543|2,784|2,914|9,946|
|fold2|Dolomite / Vesuvianite|90,770|18,346|2,784|2,914|3,143|
|fold3|Apatite / Zircon|90,770|19,056|2,784|2,914|2,433|

各fold只用未留出的8个辅助类别。三fold共享ID，不是独立总体样本。文件名组不等于经认证的物理标本身份，相关限制继续披露。

等权输入从已有seed3407的12层CLS分块缓存流式聚合为768维，保留与历史算法相同的归一化/尺度规则。不提新图像特征、不保存新的完整12层缓存。Teacher始终在原始末层上给类别；拒识分数始终是最大sigmoid。每方法阈值仅由dev_threshold的ID经验95%覆盖拟合，不是总体或逐类覆盖保证。

## 一键后台运行

从项目根目录执行：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh start
```

启动器先执行15项单元测试、来源/哈希审计，然后运行固定矩阵。start已自带setsid/nohup，无需再套nohup；断开终端后任务继续运行。不重训大骨干，也不会自动进入最终训练。

实时查看：

```bash
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh follow
```

训练期逐epoch显示fold、方法、loss、累计轮数/225、百分比和训练ETA；缓存加载与统计步骤有心跳。ETA不包含完整统计和收尾审计。Ctrl+C只退出日志查看。

状态与完成核验：

```bash
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh status
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh verify
```

status区分LATEST_SMOKE与LATEST_RUN；只有后者对应的COMPLETE说明本轮完整矩阵完成。verify检查协议、源码和产物，不启动训练。启动PID存在不等于正常完成，失败会写FAILED.json。

其他模式：

```bash
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh test
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh check  # 全开发缓存、旧分数/指标、跨种子样本预检；不训练
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh smoke  # 328个开发样本、9头各1轮，仅技术验证
bash mineral_ftof/scripts/run_p1_loss_seed3407.sh run    # 前台运行同一固定完整矩阵
```

中断后再次start，从保存的epoch和optimizer继续；源码/输入/协议变化时不允许伪装成同一运行。相同协议已完成时核验后跳过。工作锁防止本入口并发写入，不负责锁住其他历史入口，请勿同时启动旧训练。

## 输出与阅读顺序

结果：mineral_ftof/results/submission_loss_seed3407_dev_v1/<protocol_hash>/。日志：mineral_ftof/logs/submission_loss_seed3407_dev_v1/。

1. COMPLETE.json、decision.json：完整性与结论边界。
2. summary.csv / REPORT.md：本种子三fold×五方法，15行；ablation_effects.csv：18行预定差值；loss_interactions.csv：3行描述性非加性。
3. two_seed_raw.csv：30行原始配对；two_seed_summary.csv：15个fold/方法单元，每单元两种子均值及sample SD。
4. two_seed_ablation_effects.csv：36行种子内差值；two_seed_effect_summary.csv：18个fold/contrast的差值均值及sample SD。
5. two_seed_confirmation.json：六种contrast各六个fold×seed配对的方向一致标记。只是描述，不是显著性检验或部署晋级。
6. 每fold的conditional_far_ci.json、id_transitions/、paired_budget_audit.json、data_audit.json、logit_diagnostics.json及训练history/checkpoint。

消融差值采用candidate−reference，FAR负数代表候选改善；条件FAR bootstrap采用reference−candidate，正数代表候选改善。2,000次文件名组bootstrap只刻画固定模型、固定阈值下的抽样不确定性，不取代训练方差。两种子SD也不能当高置信度总体区间。

联合输出会先核验两种子开发样本paths/names及数据审计完全匹配；不跨fold当独立样本池化。技术smoke的新头只有1轮、旧头25轮，禁止比较性能，不生成正式两种子汇总。

## 模块与来源

- second_inputs.py：三组锁定父实验、真实seed身份、白名单开发缓存、分块聚合与数据审计。
- second_method.py：复用已核验损失定义，固定三新臂训练器及恢复身份。
- run_second.py：旧对照回放、15行评价、组件/ID解释、两种子配对输出、进度与完成校验。
- test_second.py：解析损失/梯度、ID-only无辅助依赖、同预算、恢复、真实身份和统计/样本匹配测试。

旧来源：xmix_dev_v1/5711d4190350fda3（seed3407多层缓存及fold1/2对照）；equal_confirm_v1/646e498878248f56（fold3/headseed3407）；submission_loss_dev_v2/b7e47ef163a6b94e（第一种子完整表）。原文件和历史失败不改写。

本轮沿用既有OvR + 辅助均匀监督的文献依据，参考[方法说明](../../../explain.md)；新增的是固定组件复核，不宣称发明新的基础损失。没有正式Threshold-ID/Test-ID/Test-OOD/v24读取，historical_operating_gate_passed和final_method_confirmed继续为false。完成后先分析两种子全表、尾类/ID代价，再交付P2同协议基线。
