# 2026-11-16 开发实验闭环补充协议

本批固定，不用结果自动选择新方法；仅复用36-ID、标准10类辅助池及两个既有ID-only Teacher。没有正式Threshold-ID/Test-ID/Test-OOD/v24评分，没有DINO/LoRA更新。不得借本入口绕过历史访问锁。

## 1. 无科学结果依赖的两组任务

一键入口先执行本目录补充，再执行既有weight_sensitivity_v1；二者不需要对方的结果，只因当前一张可见3090而资源串行。某阶段失败会记录失败，另一个独立阶段仍尝试；整体不能记为成功。数据身份或数值异常绝不自动放宽检查。

### A. 消融、剩余未知留出与归一化距离

- Teacher seeds 2027/3407；head采样seed3407。固定50轮、AdamW lr1e-3/wd0.01、ID/Aux batch各256，FP32，无早停。
- 原三折：回放equal_uniform、equal_sum、equal_idonly、equal_oe050四组50轮历史头，共24头；每项阈值/核心指标须与原记录差异<=1e-9。
- 原三折新训练：equal_uniform_only、last_sum、last_uniform，共18头。末层使用原始FP32缓存，不默认把层数实验重构Last-1当逐位等价对照。
- 按最初辅助元数据数量分组+固定哈希顺序扩展：fold4留出Muscovite/Titanite（3154张），fold5留出Rutile/Spinel（2813张）；原三对保持不变。每折保留36-ID、训练8类Aux、评价2类未知。
- 新两折训练equal_uniform、equal_sum、last_uniform、equal_oe050；两Teacher共16头。所有方法共享该折的ID和Aux样本流。
- 本组共34个新头+24个历史头，68条头分数记录；OE同时MSP/Energy，分类统一用原Teacher。
- 两Teacher×原末层/12层等权各拟合一个L2归一化Mahalanobis-LW，共4次，仅Train-ID统计；五折评价共20条记录。总计88条。

归一化距离依据Müller与Hein的ICML2025 Mahalanobis++，https://proceedings.mlr.press/v267/muller25a.html 。本地适配在拟合与查询之前逐向量FP64 L2归一化，随后沿用共享类内LedoitWolf协方差。必须称Maha++-LW适配，不冒充全部原论文配置复现，不加入扰动/层组合，不用未知评价拟合协方差。

### B. 权重邻域

原weight_sensitivity_v1/SPEC.md不改动：42个新增头、18个历史头回放、78条评分；中心/强绝对项/OE邻域均报告。不因另一批结果更好而取消此矩阵。

总新增76个头、4次协方差拟合。两组的重复中心只回放不重训；166行结果包含重复评分，不是166个独立模型或数据重复。

## 2. 输出与解释

- 每方法只由dev_threshold-ID线性5%分位数拟合部署阈值。
- 固定报告macro FAR/AUROC、ID FPR@OOD95、37类macro F1、OSCR、ID/尾类接受、尾类正确接受、匹配评价ID95的macro FAR。
- 新组输出逐类风险、90/92.5/95/97.5%预定ID校准工作点；不从曲线选新主点。
- 每个头在完整Train-ID、允许的Train-Aux及三评价角色导出logit均值、最大值、离散程度、最大值减均值、熵、KL(U||softmax)的总体/逐类摘要。训练角色只作固定模型诊断，不作为泛化成绩。
- 新两折与历史三折分开汇总，逐Teacher表保留。共享ID和重叠辅助训练集，不把10单元当10个独立骨干。
- 逐样本预测、logit和分数缓存供后续复核；本批不声称完成最终模型逐层/矿物物性解释或人工审核。

## 3. 依赖与停止规则

Aux15/20的本体审核、增加来源/标本隔离集、最终P4、阶段A扩预算、领域基线层/参数升级不在本批；这些须在相应数据/选择协议明确后单独开展。当前结果不自动改变12层、0.2+0.5、50轮和标准辅助池。

正结果：支持本协议下组件与未知类别覆盖的稳健性。负结果：收窄必要性/稳定性主张；不自动继续搜直到获胜。所有成功和失败都保留。

## 4. 技术纪律

新目录、独立协议SHA、祖先只读；来源核验、训练流对齐、epoch级AdamW恢复、每方法独立ID阈值、COMPLETE逐文件哈希。progress/FAILED是可变文件，明确排除；先最终progress，后COMPLETE。技术smoke/replay/full指针分开。至少2GB空闲，不复制完整逐层缓存、不清理任何原始数据或负结果。
