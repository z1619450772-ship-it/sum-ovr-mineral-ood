# Sum-OvR 矿物照片开放集识别：审稿复核包

**最新论文结果**：[表 1–6、补充分析和绘图说明](results/paper/README.md)。运行 `python scripts/paper_tables.py --check` 可在 CPU 上重建并核对 14 份表格，无需原始照片。

这里公开的是研究代码、模型参数和数值证据，不含原始照片。首次阅读建议从[实验索引](docs/EXPERIMENTS.md)开始。正式测试结果与开发实验分开保存。

2026 年 12 月更新：补充[训练与评估源码](reference/original/)、[开发实验表](results/development/)、[机制诊断底表](results/diagnostics/)和[20 个对照检测头](checkpoints/controls_index.json)。原有两套主模型、正式阈值和分数保持不变。

## 我们解决什么问题

给一张矿物宏观RGB照片，属于36个已知编目标签则报告具体类别，否则报告unknown。末层Teacher负责候选命名，多层OvR头负责拒识；最高支持专家不替换Teacher名称。

主模型已冻结：DINOv2-B/14、最后4块Q/V LoRA rank16、12层归一化CLS等权融合、36输出线性头；损失为ID hardest-negative＋0.2全类绝对项＋1.0均匀项。阶段A历史8轮选第7轮，阶段B固定50轮，不是早停。

## 当前结果

正式双Teacher均值：宏FAR18.9164%、宏AUROC95.5283%、FPR95 30.6605%、K+1宏F1 65.5562%、OSCR81.2358%，ID接受94.6920%。四个新增强对照FAR25.6337%–26.3581%，主方法低6.7173个百分点；Energy-bounded尾类正确接受74.7577%，略高于主方法74.3665%。全部先验归一化变体和不利结果保留。

156是评分条件数，不是156次独立训练；原表114条件加42补充条件，包含两个Teacher及相关质量场景。新增方法是冻结特征适配，不冒称原论文完整端到端复现。

## 审稿人优先看什么

1. `docs/REVIEWER_GUIDE.md`：快速复核路径及每一步能证明什么。
2. `results/tables/main_comparison.csv`：15组同DINO主对比，另有全部方法、逐种子和逐类结果。
3. `scripts/replay_results.py`：从逐图分数回算全部156条件，不依赖原图或预训练权重。
4. `data/manifests/`和`configs/`：划分、SHA、标签、正式方法与阈值。
5. `docs/METHOD.md`、`docs/LIMITATIONS.md`：组件必要性、模型解释及结论边界。

原始图片、完整DINO预训练权重、特征缓存、训练优化器、私密配置、聊天记录、第三方论文PDF和历代草稿均不上传。小型LoRA/分类头/检测头权重与数值证据保留，便于复核和推理。

安装、推理与复现命令见[英文首页](README.md)。当前包含结果回算、最终模型推理和阶段 B 驱动。阶段 A 的历史训练源码用于审阅，尚未验证为一键可移植训练入口。公开访问不代表授予代码、模型或照片的再分发许可，详见[许可说明](LICENSE_STATUS.md)。
