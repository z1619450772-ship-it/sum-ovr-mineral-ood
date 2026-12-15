# 2026-11-16：先确认阶段A预算，再决定下游实验

## 研究问题与固定比较

现有8轮Teacher均在epoch7被Calibration-ID macro accuracy选中；末期验证略降，但余弦学习率也接近0，不能证明预算充分。需要在不读正式测试、不覆盖旧模型的条件下验证更长适配的实际价值。

主比较为**新配对8轮/16轮×种子2027/3407**，不是仅把新16轮与历史8轮拼接。为实现可恢复的相同采样/增强流，新入口逐epoch重建worker并固定其种子；历史使用persistent workers，因此历史8轮只作为参考，不声称字节相同复现。两预算共享初始化、每轮样本顺序、增强种子、LoRA配置和最大学习率，余弦日程各按8/16轮设计；本实验比较完整训练预算方案，不能声称纯隔离epoch数量。

第一阶段：Train-ID90,770图，Calibration-ID5,698图；只能ID监督。DINOv2-B/14本地预训练，最后4块Q/V LoRA r=alpha=16/dropout0.05，原DINO权重冻结。224RGB，原增强和逆平方根类别权重。AdamW lr_LoRA2e-4/lr_Teacher1e-3/wd0.01，batch64，1轮warmup+cosine，AMP/clip1，固定训练完整预算，按Calibration-ID macro accuracy选最佳，精确并列取最早。没有早停，不根据OOD选epoch。

共4个新Teacher、48个Stage-A epoch。不是重新预训练DINO，也不全参数微调。优化器/调度器/AMP/最佳参数随epoch保存；每轮固定样本/增强种子保证保存epoch级恢复。中断epoch未完成的工作从该epoch起点重做。

## 为什么还包含少量阶段B

ID验证提升不等于OOD提升。每个新Teacher重新提取本预算自己的末层/等权特征，再训练四组固定对照：equal_uniform、equal_sum、equal_oe050、last_uniform；两个预算×两Teacher×三原开发折×四头=48个头。头统一50轮、AdamW1e-3/wd0.01、ID/Aux batch各256、head seed3407；每折36-ID、8类辅助训练、2类留出未知。OE报告MSP/Energy，其余最大sigmoid；接受后统一输出对应新Teacher类别。

新Teacher必须重新提取特征、重新训练检测头；不得把旧头直接挂到新LoRA。只保存FP32末层/等权紧凑缓存，不保存完整12层。四套缓存约3—4GB，启动预留>=6GB。所有图像逐次读取时核对原开发库存SHA；既有模型和结果只读。

原Calibration-ID曾参与Teacher选模，开发中仍分2784/2914做阈值/评价，按既有source_group固定哈希；必须披露开发ID非全新未选模数据。标准辅助类别留出对、ID划分和标签映射不变。严禁正式Threshold-ID/Test-ID/Test-OOD/v24图像/特征/评分，本入口不会调用旧确认脚本的最终评价流程。

## 报告与结论

- stageA_summary.csv：4个Teacher的预算、实际训练轮数、ID选中epoch和验证指标；完整history保存学习率、AMP跳步、样本顺序SHA。
- historical_stageA_reference.csv：历史8轮的ID指标，只作参考。
- stageB_summary.csv：全量60条（OE双分数）；summary_by_budget/teacher.csv保留分预算和分种子。
- paired_budget_deltas.csv：30条同seed/fold/method/score的16−8差值；配对检查写pairing_audit.json。
- 指标包括macro FAR/AUROC、ID FPR@OOD95、K+1 F1、OSCR、ID/尾类接受及匹配评价ID95的FAR；阈值各自只从dev_threshold-ID拟合。

若16轮无稳定收益，可保留8轮；若仅ID提升而OOD/尾类受损，报告权衡；若共同改善，再人工决定是否切换表示并重做必要匹配对照。两个种子/共享ID三折不当六个独立重复。没有自动选预算、没有自动延长到32/50轮、没有自动启动76头或P4。

技术smoke是单seed、两个预算标签实际2/3轮、少量ID/Aux及2轮头，共2个技术Teacher/8个技术头、10条评分；只能验证工程流程，不作8/16轮性能结论。

## 参考与边界

DINOv2：https://arxiv.org/abs/2304.07193 。参数高效适配和OOD的关系可参考X-Mahalanobis：https://proceedings.neurips.cc/paper_files/paper/2025/hash/d033407a1a4b7a75cd5f9e4575ad9fb5-Abstract-Conference.html 。文献不规定本数据集8或16轮一定充分，本项目必须靠配对预算结果作判断。
