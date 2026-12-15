# OE/M14 最终补充运行入口

2026-09-19：实现与自检已完成，**实际补充实验尚未启动，也没有新性能结果**。

## 一键后台启动

```bash
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh start
```

启动后依次执行：18项合成单测 → 真实输入只读自检 → 两个既有DINO种子的8个OE控制头 → 修订M14特征提取及12组开发选参/2个最终OCSVM → 全部模型与阈值冻结 → v23/v24补充评价 → 自动生成表格与报告。

不下载权重，不重训DINOv2或ResNet50，不改原数据、代码锁、模型或结果；新输出在 `mineral_ftof/results/oe_m14_v2/<protocol_hash>/`。它是固定预算的补充比较，不是自动搜索直到获胜。

## 实时进度

```bash
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh follow
```

显示阶段、seed、head、epoch/batch、特征提取数量；OCSVM按候选编号和阶段显示，单次拟合时每20秒更新耗时。`Ctrl+C`只退出日志查看，不停止后台训练。

一次性查看状态：

```bash
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh status
```

日志在 `logs/oe_m14_v2/run_*.log`；当前结果路径在 `results/oe_m14_v2/LATEST_RUN.json`。`progress.json`是进度，根目录`COMPLETE.json`才表示整套结束，不能把单个候选拟合结束当作全部结束。

## 可选命令

```bash
# 只自检，不启动实际训练/拟合，不访问真实测试分数或测试图像
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh check

# 前台运行同一完整固定实验
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh run

# 只训练/拟合并冻结阈值，不评价测试集（前台）
bash <workspace>/mineral_ftof/scripts/run_oe_m14_supplement.sh dev
```

如果只需小一点的显存批次，可在启动时预先指定 `start --batch-size 64 --workers 2`。它仅影响ResNet提取批次，OE头的256批次/25轮不变；执行参数进入协议哈希，改参数会进入新目录，不伪装为原配置续跑。

同一命令重新启动可复用已完整写入并校验通过的小头、候选、模型、特征和评价结果；不是逐batch优化器断点恢复，未完成的单个头从头重训。若校验失败会停止，不删除历史记录或自动改配置绕过错误。

## 完成后优先看

1. `REPORT.md`：主要比较、领域对照、配对区间与局限。
2. `comparison_summary.csv`：两个DINO训练seeds均值/样本SD；ResNet单seed的SD留空。
3. `results_by_seed.csv`：全部权重、MSP/Energy、固定Teacher/原生预测和工作点，不隐去强对照。
4. `per_ood_class.csv`：每个未知类别的FAR/AUROC，可用于论文绘图。
5. `m14/selection.json`与`*_fit.json`：选参数据、支持向量数、核值退化、拟合时间和数值重放审计。
6. `seed*/oe_*_history.json`与`ce_000_history.json`：训练损失、梯度、批次准确率；没有校准集择轮。

OE主要对照预定为λ=0.5的MSP、固定原Teacher。另报OE原生分类结果，避免将检测器与分类器收益混淆。λ0/0.2/1及Energy是预定控制/敏感性结果，不按测试成绩选择主对照。

M14使用 `mean(abs(raw_conv_output))`、第二主路径卷积，分别保留论文公式解释版和开发数据选参适配版。它不是作者原代码的精确复现；单seed、不同骨干和原文未充分披露的ν等限制会保留。

## 实际完成的发布前检查

- Bash语法检查通过。
- 18项合成单测/流程集成测试通过，包括损失、采样、数值OCSVM重放、测试访问门控、阈值、指标汇总和恢复校验。
- 真实清单、已有训练缓存、checkpoint安全读取和31个原锁定源文件哈希通过。
- 仅8张Train-ID图像做GPU前向检查：特征`8×64`、logits`8×36`，mean-abs特征非负、分数有限、原checkpoint不变。
- 未运行真实8头训练、完整领域拟合或最终测试，因而不能声称新增对照已证明提升。

耗时主要不在小头，而在ResNet图像解码/提取和RBF-OCSVM的CPU计算。没有实测完整运行时长，暂不承诺固定完成时间；启动后可用首批提取速度和候选耗时估计。单次CPU拟合的心跳不是剩余时间预测。

详细方法与复现差异：[补充实验方案](../../docs/SUMOVR_公平OE与矿物领域对照实验方案_20260919.md)。
