# P1第一步：seed2027的辅助损失2×2开发消融

制定日期：2026-10-14。方法和顺序依据根目录ACTION_PLAN.md第6节。

本文件在本轮完整结果产生前固定。实际执行协议包含本文件、脚本及输入哈希。

## 数据与结构

- 仅Train-ID、Train-Aux、Calibration-ID的已有seed2027开发缓存。
- 36个ID类，Train-ID 90,770；辅助池21,489，每fold排除留出两类。
- Fold1 Barite/Molybdenite；Fold2 Dolomite/Vesuvianite；Fold3 Apatite/Zircon。
- dev_threshold 2,784；dev_id 2,914，三折共享；dev_ood来自被排除的辅助类别。
- Teacher与ID-only LoRA seed2027冻结，分类始终使用末层Teacher。
- 新OvR头使用既有12层等权融合，不提取新图像特征。

## 固定矩阵

|名称|ID损失|绝对负项|均匀项|处理|
|---|---|---:|---:|---|
|equal_idonly|OvR真类+最难负类|0|0|三折新训|
|equal_uniform_only|相同OvR|0|0.5|三折新训|
|equal_sum|相同OvR|0.2|0|回放已完成closure|
|equal_uniform|相同OvR|0.2|0.5|回放已完成closure|
|last_uniform|相同OvR|0.2|0.5|回放独立骨干父运行，末层表示|

uniform-only不是加权softmax-CE OE。ID-only不转移或前向辅助特征；保留辅助抽样索引哈希只用于预算审计。训练后可在允许的辅助样本上导出描述性分布，不因此改称训练曝光。

## 训练与校准

两组新头共6个，各25轮、batch256、AdamW lr0.001、weight_decay0.01、FP32，总8,875步。头样本流3407，从同一冻结Teacher权重初始化。ID平方根逆频率权重、每epoch抽样流、并列和尾batch规则沿用父协议。

主分数最大sigmoid；每方法阈值仅dev_threshold-ID拟合95%经验接受目标。按该阈值评价全部开发样本，另报ROC匹配ID95；不从OOD曲线选择阈值。

仅技术smoke使用预定328个开发样本、1轮、batch32。旧头仍为25轮，smoke所有指标不可用于性能比较。完整矩阵无smoke择优规则。

## 假设、输出和负结果

六个预定比较：完整vs去绝对；完整vs去uniform；完整vs无辅助；仅绝对vs无辅助；仅uniformvs无辅助；等权vs末层。

输出15行summary、18行差值、3行f11−f10−f01+f00描述性非加性；不是显著性或因果协同检验。FAR差值为candidate−reference；条件bootstrap采用reference−candidate，字段名明确方向。

每fold保存配对预算/数据审计、各头分数logit、ID转移、logit均值/最大值/熵/饱和比例诊断。对6项对比各作2,000次类别分层文件名组配对FAR bootstrap；smoke仅100次。区间固定模型/阈值/类别，不表示训练随机性或真实标本独立性。

不根据结果选择赢家、隐藏无辅助更优的配置、变更旧gate或启动下一种子。第二种子按固定计划准备，当前decision不得宣布最终确认。

## 完成与恢复

checkpoint含run hash、fold、arm、种子、初始化哈希、optimizer和epoch；源/输入/角色不匹配拒绝恢复。同协议完成后校验并跳过。NaN报错；合法但饱和的低区分结果完整保留，并在诊断中显式记录，不能自动切换max-logit来提高指标。

不读取正式Threshold-ID/Test-ID/Test-OOD/v24，不改旧manifest、消耗锁、来源或锁定代码。此处未做标准特征/矿物领域基线，不声称全部论文实验已完成。
