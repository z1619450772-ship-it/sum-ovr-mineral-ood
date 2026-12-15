# 固定正式评价协议 v1（2026-11-19，当前方案尚未正式评分）

## 本入口不再训练

复用`final_heads_train_v1/b9c9cc98d89ed815`的12个新50轮头和2个无辅助ID-only头，历史阶段A8轮Teacher seeds2027/3407固定。只允许Train-ID拟合统计基线、Train-ID内部验证+全部10类Train-Aux选择领域OCSVM，随后固定所有模型。不更新DINO/LoRA/Teacher/头、不新增超参搜索。

完整运行由用户启动，显式`--allow-final-test-ood`。交付时只做单测、只读check和**开发图像技术smoke**；不得代用户启动正式评价。v24不在本入口。历史测试/审计访问已存在，不称全新盲测。

## 固定数据、分数与比较范围

manifest SHA58e264d7ea28f50a5f76eaaef9af42ffb7086b106530ae919480afedb36aa59d；正式Threshold-ID5609、Test-ID11492、Test-OOD15类32579。Train-ID90770，10类Train-Aux21489，Calibration-ID5698不加入最终头训练。

每个DINO Teacher16分数：

- 原末层MSP、MaxLogit、Energy(T=1)、全90770 bank kNN-50、共享类内LedoitWolf Mahalanobis、ViM主空间512。
- 相同等权12层表示的kNN-50和Mahalanobis-LW，明确作为表示匹配控制，不能混同原末层经典实现。
- 6个OvR分数：equal完整0.2/1.0（主方法）、equal ID-only、equal sum-only0.2、equal uniform-only1.0、last sum-only0.2、last完整0.2/1.0。
- equal OE1.0的MSP/Energy。主表全部接受后用原末层Teacher分类；不把OE原生argmax择优混入。

领域系统另表：固定ID-only ResNet50 seed2026/15轮、原生36类分类器；MSP、Energy、浅层mean-abs64维+OCSVM嵌套适配、字面带宽诊断。沿用每类200张7200 Train-ID bank、内部5756/1444，固定两种有效nu=.1/.5，标准化后gamma=1/64（此前scale与1/d等价，不冒充更多独立带宽），用全部10类允许Train-Aux和内部验证ID macro AUROC选nu，平局固定顺序，再全bank重拟合。层不再搜索，不用Test选nu/层。字面nu=.5/gamma2048无标准化保留为诊断；两OCSVM另报原生严格score>0工作点，零接受错误率保留null。并非作者完整复现，跨骨干系统优势不归因单一模块。

## 三个固定质量情形：不择优替代

1. 原始协议：全部正式图片，原读取策略不做EXIF矫正；仅已确认SHA的Goethite/2121.jpg允许原始容忍截断解码。其他图严格加载；所有字节匹配已锁定全量审计，不能静默跳图。
2. 严格质量子集、固定原阈值：排除严格解码错误、固定pHash<=4的跨角色/跨标签候选端点；同角色同标签精确字节/完整RGB像素重复簇按固定路径SHA留一。候选不是人工确诊，不据性能修改规则。
3. 同一严格质量子集，阈值只在剩余Threshold-ID按同一线性5%分位数重算。只检验ID校准敏感性，不由OOD选阈值。

质量排除路径/数量在模型测试分数读取前锁定，全部方法与两个Teacher共用。不能消灭某个ID或OOD类；否则停止。原始与补充结果分表、全部保留。人工本体/标本/来源许可不作运行前置，未验证限制仍披露。

## 执行顺序与访问锁

核验源/模型/数据审计 → 固定质量子集 → 拟合Train-ID统计/领域控制 → 提取所有方法Threshold-ID、保存全部原始/严格ID95阈值 → 锁THRESHOLDS → 写全局正式评价消耗锁 → 提取Test-ID/Test-OOD并统一评分 → 全部指标/CI/表格独立锁定。

同一协议可断点恢复，不同协议拒绝复用全局消耗锁。已COMPLETE重跑只校验；不能看结果后改源/参数再自动重读。check/smoke不写正式消耗锁。smoke只用Calibration-ID两个固定开发分区和Train-Aux少量样本，不读正式图像或旧正式评分；其OOD为已曝光类，仅技术验证，不能用于论文性能结论。

## 工程、指标与报告

无外部下载。DINO FP32 batch64、ResNet batch128，shard512可恢复；只保存末层/等权紧凑特征，不保存正式12层全量bank。4个DataLoader worker、固定模型无AMP/TF32。原Teacher线性推理chunk2048、kNN查询chunk128/全bank，完整Train-ID统计不截断。需至少3GB余量，不删除旧文件。

指标复用既有submission_eval：macro/micro FAR与AUROC、ID FPR@OOD95、37类macro F1、OSCR-v2、ID/尾类接受与正确接受、接受ID错误、逐类及匹配ID95 FAR。两个Teacher的均值/sample SD只描述训练随机性，ResNet单seed SD为null；不把方法或质量情形当独立重复。原始主方法与Energy/OE-MSP/sum-only各seed做2000次固定模型/阈值、分类别文件名组的配对FAR条件bootstrap，明确不是标本级或训练置信区间。逐类Wilson仅用于计数比例，不套AUROC/F1。

每seed16个DINO分数×3质量情形=96行；领域4校准+2原生×3=18行，共114行。字面诊断不进入“击败基线”计数；保留所有失败、undefined、ID代价。输出全部逐seed原始数值、双seed汇总、领域表、配对效果、逐类风险、分数/路径证据和完整SHA。
