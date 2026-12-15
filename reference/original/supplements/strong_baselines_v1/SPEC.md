# 强基线补充实验：固定方案（2026-11-28）

## 目的与范围

检验当前 Sum-OvR 的大幅优势是否仍能超过更有针对性的检测目标，而不是增加一批没有辅助监督的弱参考。不修改现有主方法、论文数值、冻结结果或正式测试消耗记录。本批完整训练由用户运行脚本启动。

以下都是**冻结特征、预算匹配的本地适配**，不是 Energy/ImOOD 原论文的端到端复现。特别是 ImOOD 没有更新骨干、没有双增强图像或 PASCL 分支，不能据此声称优于原论文全部设置。若后续需要这种结论，应另做联合训练比较；本批不能替代它。

## 数据纪律

- 两个既有 ID-only Teacher：2027、3407；历史阶段 A 为8轮，本批不重训。
- Train-ID：36标签90,770张；Train-Aux：原10标签池，每折只使用8标签训练，另2标签用于开发OOD评价。
- 五组原有、元数据确定的留出：Barite/Molybdenite；Dolomite/Vesuvianite；Apatite/Zircon；Muscovite/Titanite；Rutile/Spinel。不是根据正式分数挑近邻。
- 原 Calibration-ID 5,698张沿用原文件名组划分为 dev_threshold 与 dev_id，前者只定阈，后者报告已知性能。文件名组不是已经确认的物理标本身份。
- 模型优化和能量间隔拟合均不使用 dev_id/dev_ood。每个方法在 dev_threshold-ID 上独立取线性5%经验分位数，目标接受率95%。实际开发ID接受率不保证恰好95%。
- 正式 Threshold-ID、Test-ID、Test-OOD 和 v24 的特征、分数、图像均不由本入口加载。旧输入类可能读取含这些角色的 manifest 元数据；不将此写成“从未见过测试元数据”。
- 五折共享ID、辅助训练池相互重叠；只有两个Teacher训练种子，不是十次独立训练。已有开发/历史正式测试接触，不称新的盲测。

## 新增训练矩阵

每个seed/fold固定训练10个头，完整共100个头；各50轮，固定末轮，不按开发或正式OOD挑epoch。统一 FP32 AdamW lr=0.001/wd=0.01，ID/Aux名义batch各256，头采样seed3407。新头逐epoch核对与主方法相同的ID/Aux索引流。没有随机图像增强、特征重提取、早停或自动扩预算。

### 1. Energy-bounded：4头

36类线性头沿用Teacher初始化。ID目标为与主方法一致的平方根逆频率加权CE；辅助目标是原Energy论文的两项平方hinge：

`L = CE_ID + λ [mean relu(E_ID−m_in)^2 + mean relu(m_out−E_Aux)^2]`，`E=−logsumexp(z)`。

λ∈{0.01,0.1}；间隔倍率g∈{1,2}，共4组。由于DINO线性头logit尺度不同，不照搬CIFAR的−25/−7：在初始头的Train-ID能量上先计算中位数m及尺度s=max(q90−q10,1)，设`m_in=m−g*s/2`、`m_out=m+g*s/2`，随后固定。这是**本项目明确声明的尺度适配规则**，不是原论文默认超参，也不是验证集最优值。

评价原始已知分数logsumexp及ImOOD官方后处理归一化版本（系数1），全保留，不看结果后挑哪一个算“Energy”。

### 2. BinDisc：4头

独立单输出ID/Aux检测器，ID=1，Aux=0；**不是新增第37类的多类Softmax**。普通分类分支仍是36输出；共同候选命名始终来自原Teacher。

- 普通BCE：ID分类分支使用平方根逆频率加权CE。
- ID均衡BCE：对ID检测损失用Train-ID先验倒数加权并按批内权重和归一化；Aux仍按类均衡采样。其余相同。
- Logit-adjusted CE + 普通BCE：分类分支使用`CE(z+log(prior), y)`且不再叠加逆频率CE，作为ImOOD的匹配控制。
- 容量匹配MLP-BinDisc：检测器为768→36→ReLU→1，共27,721个检测参数，与主方法OvR的27,684接近，避免仅与769参数的线性二分类器竞争。隐层初始化复制Teacher，末输出层全0。这是本项目的容量控制，不冒充原论文默认网络。

四个头检测损失权重均0.5，ID/Aux两角色各半质量（包括最后不足256的ID批）；分类分支只用于其原生分类诊断/长尾后处理，不替代共同命名器。线性检测器权重和偏置初始化为0；MLP的末输出层为0，避免额外随机初始化差异。

普通BCE和先验倒数加权BCE都属于直接ID/OOD监督；保留两者是为了避免只提供受长尾偏置影响的弱二分类对照。每个头同时报告原始检测logit和ImOOD先验归一化分数；logit与sigmoid单调等价，使用logit避免数值饱和制造同分。

### 3. ImOOD训练期校正：2头

沿用作者代码的主要计算：ID平滑后验0.8 one-hot+0.2/K，Aux后验来自检测模型自身36类分支并detach；类别先验只取Train-ID频数。增加可训练K维gamma映射，计算beta、校正delta和BCE，同时优化gamma约束。检测损失权重∈{0.5,1.0}；分类分支使用logit-adjusted CE。

实现与作者公式/代码的BCE及gamma梯度做数值测试；beta和检测logit在delta中均detach，delta截断[0.1,10]，ID再截至≥1、Aux≤1。gamma的最小值1e−4；采用log空间/FP64中间运算防溢出。gamma约束跟随作者代码`relu(log(beta)+logsigmoid(g.detach()))`，不把它错写为未经变换的另一种惩罚。

本地适配：gamma的线性权重和偏置均0，即初始gamma=1；原作者的随机映射初始化不照搬。没有原论文联合训练的对比学习分支。训练期校正后按作者方案直接使用检测分数，不再叠加一次后处理归一化。

## 回放与后处理对照

- 同seed、同fold、同0.2/1.0与50轮的既有Sum-OvR，只读开发score pack，逐样本路径/标签/预测对齐，并核对原指标至1e−9。
- 既有同范围OE1.0头：回放MSP与Energy，另报告ImOOD归一化Energy。此OE仍不是Energy-bounded训练，不能合并命名。
- fDBD（ICML 2024）：在真实末层Teacher权重、偏置与Train-ID样本均值上计算各类边界距离和/中心距离。它与早期旧OvR头fDBD试验不同，本批属于统一Teacher配置下的新参考，不把两次算独立确认。
- NECO（ICLR 2024）：Train-ID中心化协方差取主方向，按论文式(6)将**原始特征h**投影后的范数与h范数相除，ViT再乘MaxLogit。固定维数64/256/512全报告，不在正式OOD上选维。与小型类别数的DINO-LoRA是否满足神经坍塌假设，不作预先保证。
- ImOOD后处理：`known_score += log(mean_k(posterior_k/prior_k))`；Energy和BinDisc使用官方系数1。它不是训练期ImOOD，也不能当两个独立方法训练重复。

## 统计与交付

每seed/fold 26条分数条件，完整260条：新增Energy8、BinDisc8、ImOOD2，加主方法1、OE3、fDBD1、NECO3。所有组合输出，脚本不自动选最优、不剔除胜过主方法的基线、不自动启动正式评价。技术smoke沿用完整Train-ID元数据先验，不用均衡小子集把长尾校正退化为常数。

统一指标：宏FAR、宏AUROC、ID误拒@OOD检出95%、37类宏F1、OSCR、ID接受率、尾类接受/正确接受、接受ID错误比例，另有ROC上匹配ID95的宏FAR。后两种95%口径必须区分。

结果包括逐seed/fold、按Teacher汇总、逐类风险、相对主方法配对差值、末段损失与参数量诊断、每个分数的阈值与逐图分数、源码及输入哈希。描述性均值/SD不当作十次独立实验或训练总体置信区间。完整训练结果出来后，先核查优化与ID代价，再制定一次性的追加比较规则；不自动把开发结果写成正式主表。

## 文献与实现核对入口

1. Liu et al. Energy-based Out-of-distribution Detection. NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html ；作者训练实现：https://github.com/wetliu/energy_ood/blob/master/CIFAR/train.py
2. Bitterwolf et al. Breaking Down Out-of-Distribution Detection: Many Methods Based on OOD Training Data Estimate a Combination of the Same Core Quantities. ICML 2022. https://proceedings.mlr.press/v162/bitterwolf22a.html
3. Liu et al. Rethinking Out-of-Distribution Detection on Imbalanced Data Distribution. NeurIPS 2024. https://papers.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf ；作者实现：https://github.com/D2I-ai/imood/blob/main/models/base.py
4. Ben Ammar et al. NECO: NEural Collapse Based Out-of-distribution detection. ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/04b84142b99dae8560b517401e6e5275-Abstract-Conference.html
5. Liu and Qin. Fast Decision Boundary based Out-of-Distribution Detector. ICML 2024. https://proceedings.mlr.press/v235/liu24ax.html ；https://github.com/litianliu/fDBD-OOD

2026-11-28已在线核对以上原文/作者实现。运行时不联网、不下载安装依赖。
