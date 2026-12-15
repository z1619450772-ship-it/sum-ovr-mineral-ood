# MINERALS14_REPRO_SPEC — minerals-14-00627 (Ji et al. 2024) 同表复现对比规范

版本：v1.0（任何 Test_OOD/v24 读取前冻结）
日期：2026-08-19
地位：对已消耗 v23 Test_OOD 与 v24 的**有文档记录的非调参二次读取**（documented, non-tuning rerun），已获用户授权（2026-08-19）。两个消耗锁（`results_final_eabv_holdout/.test_ood_consumed`、`results_v24_prospective/.v24_consumed`）不删除、不修改；本实验为附加基线，与既有冻结方法完全隔离。

## 1. 目的

Ji et al. 2024（Minerals 2024, 14, 627）是与本项目同问题、同数据谱系（CUGB 矿物库、36 个 ID 类）的领域方法：ResNet50 + 逐层通道全局平均池化特征 + OCSVM 检测。原文 OOD 集（15 类 18,368 张）与本文 Test_OOD（15 类 32,579 张）不同，原文数字只能外部参照。本实验在 **v23 协议**上忠实复现该方法，作为"无 aux 数据"组的领域基线，与冻结的 8 方法主表同表对比。

## 2. 纪律承诺（先于任何读取）

- 基线的全部架构、训练配方、选层规则、OCSVM 超参、阈值规则在本文件中写死；
- **结果无论方向如何全量报告**；基线结果不得用于修改任何冻结方法、阈值或论文主表选取；
- 选层与阈值拟合只使用 Calibration-ID、Threshold-ID、Train_OOD（合法开发数据），绝不使用 Test_OOD/v24；
- 单次运行同时评估 v23 Test_OOD 与 v24，之后两个 OOD 集对该基线同样视为消耗。

## 3. 冻结实现决策

### 3.1 分类器

- torchvision ResNet50（ImageNet-1K v2 权重），fc 替换为 36 类线性头；
- 训练数据：`manifests_final/fold1.csv` 的 train_id 行（90,770 张，36 类），**ID-only，不用 Train_OOD**（归入"无 aux 数据"组）；
- 训练配方（原文未报告，采用本项目标准）：RandomResizedCrop(224) + 水平/垂直翻转 + RandomRotation(15) + ColorJitter + ImageNet 归一化；AdamW lr=1e-3，batch=64，15 epochs，sqrt-inverse 类权重，seed=2026；
- 评估变换：torchvision 权重自带标准变换（Resize 256 → CenterCrop 224 → ImageNet 归一化）。

### 3.2 候选特征与 OCSVM

- 候选层：ResNet50 全部 Conv2d 模块的输出做通道维全局平均池化（GAP），按前向顺序 1-based 编号，共 53 个候选（原文 Keras 计 49 层，框架计数差异如实披露）；
- 特征缩放：StandardScaler（仅在 OCSVM 拟合子集上拟合）；
- OCSVM：sklearn `OneClassSVM(kernel="rbf", gamma=1/C, nu=0.5)`，C 为该层特征维。原文 σ=1/|x| 的核形式与 sklearn gamma 的对应关系存在歧义，此处按"gamma=1/C"解读并披露；nu 原文未报告，取 sklearn 默认 0.5；
- **选层扫描拟合子集**：train_id 确定性 cap 200/类（namespace `minerals14-ocsvm-sweep-v1`，≤7,200 样本）；
- **最终拟合子集**：train_id 确定性 cap 500/类（namespace `minerals14-ocsvm-final-v1`，≤18,000 样本）；
- **选层规则（m14-fair）**：对每个候选层，在 Calibration-ID ∪ Threshold-ID（ID 侧）与 Train_OOD 确定性 cap 500/类（namespace `minerals14-ocsvm-auxsel-v1`，≤5,000 样本；OOD 侧）上计算 Overall = mean(ID acc, OOD acc)（native sign 判定），取 Overall 最高的层；并列取编号小者；
- **忠实变体（m14-faithful）**：层固定为先验的第 2 号候选（对应原文"第二层"结论，不经过任何选择）。

### 3.3 工作点与指标

每个变体报两个工作点：

1. **native**：sign(decision_function)（阈值 0），报原文三件套 ID acc / OOD acc / Overall（与原文形式可比）；
2. **protocol95**：阈值 = decision_function 在 Threshold-ID 上的 5% 分位数（95% ID 覆盖，与本文全部方法同一工作点纪律），用 `evaluate_method` 报 macro FAR / macro AUROC / FPR95 / K+1 F1 及逐类 FAR。

分类预测：ResNet50 argmax（native 管线）；protocol95 的 K+1 F1 同样用该 argmax。

### 3.4 一次性读取与输出

- 单脚本 `scripts/run_minerals14_repro.py` 一次运行完成：训练 → 选层扫描（不用 Test_OOD/v24）→ 最终拟合 → v23 Test_OOD 与 v24 各评估一次；
- manifest 校验：`manifests_final` 走 `verify_manifest_lock`；`manifests_v24` 走 v24 锁校验（含 spec SHA、base 行一致性）；两 manifest 的 ID 行逐字节一致时复用同一套特征；
- 输出 `results_minerals14_repro/<token>/metrics.json`，记录：本 spec SHA、两 manifest 锁 SHA、ResNet50 checkpoint SHA、训练配置、选中层编号、实现文件 SHA、全部指标；
- 结果写入论文"无 aux 数据"基线组，并在文中说明与原文数字不可直接比（数据/划分/OOD 集不同），同表数字以本复现为准。

## 4. 预先承诺的解读框架

- 若冻结方法（OE-HACM/EABV）在同表上优于该领域基线 → "胜过可比矿物领域方法"的条件获得同表证据；
- 若该基线在某指标上更优 → 如实并列报告，并在讨论中归因（如 OCSVM 的无阈值工作点差异、ResNet50 表示差异），不得据此回改主方法或主表。
