# P1第二微调种子：seed3407辅助损失复核

制定日期：2026-10-14（北京时间）。依据ACTION_PLAN第6节，继承第一种子的固定矩阵与25轮预算。

第一种子b7e47ef163a6b94e已完成；本轮不根据其有利结果更换损失、类别或工作点。

## 固定数据与真实种子

- 使用既有ID-only LoRA/Teacher seed3407，头样本流3407。
- 来源由Teacher参数、LoRA参数和父缓存哈希核验；与seed2027实际参数不同，不把单纯头样本顺序当独立骨干。
- 同一个DINOv2预训练底座、相同开发数据，不是独立新数据集。
- Train-ID90,770；辅助池21,489；每fold排除留出两类。
- Fold1 Barite/Molybdenite；Fold2 Dolomite/Vesuvianite；Fold3 Apatite/Zircon。
- dev_threshold2,784、dev_id2,914；三fold共享ID。
- 仅读取Train-ID/Train-Aux/Calibration-ID已有缓存。seed3407多层源为xmix_dev_v1/5711d4190350fda3，逐块归一化等权聚合为768维，不新建完整12层缓存、不读新图像。

## 新训与回放

三fold各新训equal_idonly、equal_uniform_only、equal_sum，共9个小头，各25轮、batch256、AdamW lr0.001、weight_decay0.01、FP32，8,875步。

四种loss权重固定为(0,0)、(0,0.5)、(0.2,0)、(0.2,0.5)，ID目标都是同一OvR真类+最难负类与平方根逆频率权重。

equal_uniform/last_uniform：Fold1/2从xmix父运行，Fold3从equal_confirm_v1/646e498878248f56/fold3/headseed3407回放。分数以旧缓存为主值，重新计算只做容差验证；不改旧结果。

无辅助组训练不前向辅助特征，辅助索引仅匹配审计。三个无辅助头相同是预期，不当独立训练证据。

## 指标、输出与两种子分析

每方法在dev_threshold仅ID经验95%分位数校准。主分数最大sigmoid，分类用冻结末层Teacher；保留FAR/AUROC/K+1F1、两方向ID95/OOD95、OSCR、总体/尾类接受率与正确保留、ID转移和logit分布。

沿用6个预定contrast、每项2,000次固定模型/阈值的文件名组条件FAR bootstrap。新结果15行summary、18行差值、3行描述性交互，不称因果协同。

完整结束后先核验两种子的fold、sample paths/names、数据审计和head seed一致，再输出30行two_seed_raw、15行逐fold/方法均值和sample SD、36行配对差值、18行差值均值和sample SD。先在seed内比较，再跨两个seed汇总；三fold共享ID，不跨fold拼成独立样本。

two_seed_confirmation的方向一致标记是描述性结果，不是统计显著性、总体覆盖保证或晋级gate。均公开负结果与ID代价，final_method_confirmed/historical_operating_gate_passed仍为false。

## 技术与执行边界

smoke预定328样本、9头各1轮、batch32；旧对照仍25轮，不用smoke指标比较方法，也不在smoke导出正式两种子结论。

有run hash、初始化/seed/source身份、optimizer和epoch恢复；完成同协议校验跳过。单元测试核验与第一阶段训练器损失/更新一致、真实Teacher身份、源目录映射和两种子统计。

本轮不延长预算来追指标、不读取正式Threshold-ID/Test-ID/Test-OOD/v24、不调整旧gate、不启动最终训练。完成后按计划审阅两种子，再补同协议经典/OE/矿物领域对照。
