# P2-B：矿物领域同协议开发对照固定方案

日期：2026-10-14（北京时间）。执行前与代码、输入一起计算SHA并写入protocol.json；本文不是已完成结果。

依据ACTION_PLAN第7.4节，检验已有等权多层+sum_uniform相对矿物领域适配系统的表现。主候选固定，不依据本轮结果另选方法。历史P2-A完整结果a1d9ff6c95e5145c回放。

## 数据与模型

- 只使用v23 Train-ID、Calibration-ID和Train-OOD开发池；不读取正式Threshold-ID/Test-ID/Test-OOD/v24图像或分数。
- 三fold留出物种沿用P2-A。完整dev_threshold=2784、dev_id=2914；OOD分别9946、3143、2433。ID共享，三折不是独立总体重复。
- ResNet50已有ID-only seed2026、15轮检查点，36类、90770张Train-ID。校准集参与过旧模型开发，结论限定开发确认。没有新骨干训练。
- 固定主路径第2卷积layer1.0.conv1，排除projection共49层，64通道；按原始卷积输出计算mean(abs(f))，位于BN/ReLU之前。不同框架的层映射属于公开适配，不声称作者代码逐字复现。
- 使用已有权重对应的torchvision ImageNet1K_V2预处理：短边232、中心裁剪224、ImageNet标准化、RGB。batch128、FP32、cuDNN deterministic=true/benchmark=false/TF32=true，matmul TF32=false，与原始缓存生产设置对齐。
- 仅复用经SHA/元数据/图像抽查验证的旧Train-ID bank与Calibration-ID原始特征/logits，不读取或沿用旧OCSVM选参/测试结果。16图抽查用填充batch128复现旧计算形状，重复填充不进入拟合或评价。Train-Aux新提取64维特征和36维logits，512张一分片，逐图SHA校验，可恢复。

## 预定矩阵

1. 主领域适配m14_nested：Train-ID每类路径SHA最多200张，固定7200张；内部按source_group的SHA mod5划分5756拟合/1444验证，文件名组不相交。
2. 四个名义配置ν={0.1,0.5}×gamma政策={1/d,scale}，StandardScaler只拟合内部Train-ID。内层ID验证对本fold允许8类Train-Aux的macro AUROC最大者胜出；1e-12内并列按固定网格顺序。
3. 当前fold留出两种OOD、dev_threshold和dev_id均不参与选参。选定后在全7200张bank重拟合Scaler/OCSVM，gamma政策按新拟合数据重新计算。
4. 标准化后scale与1/d通常等价；记录实际gamma，不把名义四配置宣传成四个不同带宽。
5. m14_literal附表：不标准化、ν=0.5、gamma=2048。原文σ=1/d与exp(-距离平方/(2σ²))字面换算给gamma=d²/2；ν=0.5为未明确披露参数的实现假设。模型只拟合一次Train-ID，三fold复用。
6. 同一ResNet的MSP、Energy控制，并使用ResNet原生分类标签。与DINO比较为跨骨干系统比较，不能单独归因给检测模块。
7. 两个DINO微调seed2027/3407的equal_uniform直接回放P2-A，同paths/names，完整指标1e-12重放一致。没有新DINO头训练。

OCSVM使用sklearn RBF、tol=.001、cache512MB、shrinking=true、max_iter=-1，检查fit_status=0。保存纯数字NPZ模型，并和sklearn决策函数抽查到atol1e-8/rtol1e-9。预定12个内层拟合+3个重拟合+1个字面式拟合，不做额外层搜索。

## 阈值、指标与边界

主比较每方法仅用dev_threshold的ID经验95%分位阈值，score>=threshold接受；公开实际校准和评价接受率、并列比例，无总体或逐类95%保证。

OCSVM原生decision>0另报；大量常数/零分数、原生全部拒识均保留，零接受时accepted_id_error=null，不能填0。

完整输出18行summary（12领域+6DINO）、15行main_comparison（不含字面式）、6行native_workpoints、24行系统差值；两个DINO种子每fold的3行mean/sample SD另表。ResNet只一个训练种子，标N=1，不生成±0。

报告macro/micro FAR、macro AUROC、K+1 macro F1、OSCR v2、两方向FPR95、ID95匹配FAR、总体/尾类接受率及正确接受率。每个DINO seed相对4领域方法做固定模型/阈值下分物种文件名组bootstrap，2000次，24个条件区间。不得称训练不确定性或独立外部验证。

技术smoke：bank每类8张共288、Calibration每类每分区2张共144、Aux每类4张共40。全部3fold与相同代码路径，仅验证数值、角色和输出，不用于排名判断。完整运行由用户在后台启动。

完成后审阅全部正负结果，再进入P3解释材料及P4冻结；保留历史ID/尾类保护失败，final_method_confirmed仍false，不自动扩展训练或读取最终集。

## 文献与实现依据

- Ji等，Identifying Minerals from Image Using Out-of-Distribution Artificial Intelligence-Based Model，Minerals 2024,14,627：[DOI](https://doi.org/10.3390/min14060627)。本地原文MVA-Energy/references/minerals-14-00627.pdf；浅层mean-absolute表示、RBF及层选择策略见原文方法部分。本实验固定层并公开框架、数据、训练预算、标准化、ν与带宽差异，原文82.1%检测accuracy不能作为本协议AUROC引用。
- [scikit-learn OneClassSVM官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html)：gamma='scale'为1/(d*X.var())，ν不是测试ID接受率的保证；实际安装版本写入protocol。
- 本地旧复现domain.py只复用mean_abs、fit_model、rbf_decision等数值函数，旧Inputs和旧Extractor不实例化，避免扩大角色访问。
