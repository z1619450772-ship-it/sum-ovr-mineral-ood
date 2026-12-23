# Paper tables and diagnostics · 论文结果复核

Snapshot: 2026-12-17 technical revision. These are **replays**, not a new evaluation. Tables 2–3 use the frozen v23 test scores. Tables 4–6 use two Teachers × five development folds (eight auxiliary labels for fitting and two held out per fold). The ten cells share data and are not ten independent training runs.

| Paper | Public table | Source and interpretation |
|---|---|---|
| 1 | [Cohort](T1_cohort.csv) | Counts from the [split manifest](../../data/manifests/); the six roles total 167,637 photos. |
| 2 | [Comparison](T2_comparison.csv) | 14 controls and Sum-OvR. Mean and sample SD across two fixed Teachers; see [full precision](../metrics/combined_summary.csv). |
| 3 | [Ablations](T3_ablation.csv) | Last layer vs equal readout; no auxiliary supervision, uniform only, absolute only, both. |
| 4 | [Loss coefficients](T4_loss.csv) | [Fold records](../development/weight_confirmation_dev_v1/all_folds_raw.csv) plus tail correct-and-accepted recomputed from the compact development scores. |
| 5 | [Layer fusion](T5_fusion.csv) | [40 paired cells](../development/layer_weight_dev_v1/cells.csv); independently refitted heads. |
| 6 | [Stage B budget](T6_budget.csv) | [50/75/100 epochs](../development/strong_budget_dev_v1/summary.csv); same five methods at every budget. |

表 2–6 的性能指标均为百分数，差值按未舍入值计算。正式测试中，Sum-OvR 的宏 FAR 为 18.92%，已知接受率为 94.69%，尾类正确且接受率为 74.37%。相对冻结特征的 ImOOD 适配，宏 FAR 低 6.72 个百分点；相对 Energy-bounded，尾类正确且接受率低 0.39 个百分点。表 4、5 的 14.29% 和 14.28% 来自不同的开发期拟合。对齐 ID95 是离线比较，不修改正式阈值。

## Replay from the repository root

After [installation](../../README.md), use standard Python (without `-O`). No network, GPU, photographs or DINOv2 weights are needed for these commands.

```bash
python scripts/check_release.py
python scripts/replay_results.py
python scripts/paper_tables.py --check
python -m pytest -q
```

The paper script writes to `outputs/paper/` and checks all 14 CSVs here. The separate score replay checks the underlying 156 formal conditions. The [compact development inputs](../scores/development/) contain only numeric vectors: support scores, known class indices, naming correctness and local unknown groups. [Export code](../../reference/analysis/export_paper_scores.py) documents the original archive extraction; it is not needed for replay.

- [评分与定阈](dev_scoring.csv)：阈值与 FAR 为 0–1。候选评分、最大评分沿用旧阈值、最大评分另行定阈的平均宏 FAR 依次为 16.72%、19.47%、14.29%。
- [分支分歧](分支分歧_接受样本规模.csv)：按两个模型的接受判定次数计，非独立照片数；[误收去向](误收去向_口径核查.csv)的分母为对应未知类的误收判定数。
- [尾类配对差值](尾类差值_条件区间.csv)：按标签分层，以文件名来源组作配对自助抽样，2,000 次；区间以已有模型和标签为条件，不估计跨训练方差。分组与筛查统计由 [paper_groups.py](../../scripts/paper_groups.py) 计算。

## Quantitative figures

Install Matplotlib and a Chinese font (WenQuanYi Zen Hei). Run `python scripts/plot_results.py` for figures 3, 5, 6 and `python scripts/plot_paper.py` for figures 4, 7, 8. Outputs go to `outputs/plots/`. See the [70 coverage points](../diagnostics/coverage.csv) (rates in 0–1), [paired intervals](../metrics/append_conditional_far_ci.json), [per-label results](../tables/per_class.csv) and [Barite contributions](../scores/development/barite.csv). Figure 8 uses a held-out development label and omits the photographs. Figure 5 redraws archived quantiles, not raw logits. For the architecture and training implementation see the [method](../../docs/METHOD.md) and [research code](../../reference/original/).
