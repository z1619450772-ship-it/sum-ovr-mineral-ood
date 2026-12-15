# Experiment map · 实验与复核索引

This update adds historical code, development results and comparison weights. It does not add new test observations. Start with the [formal results](../results/tables/main_comparison.csv), not an early pilot. All paths below are relative to the repository root.

## Which evidence answers which question?

|Question|Evidence|Interpretation|
|---|---|---|
|Does the model reject unfamiliar mineral labels?|[Main comparison](../results/tables/main_comparison.csv) · [per seed](../results/tables/per_seed_original.csv) · [per class](../results/tables/per_class.csv)|Formal v23 evaluation; fixed Threshold-ID calibration.|
|How do the same frozen features compare under other objectives?|[Strong controls](../results/development/strong_baselines_dev_v1/) · [50/75/100 epochs](../results/development/strong_budget_dev_v1/)|Development comparisons; the four final controls use frozen-feature adaptations.|
|What changes when a loss term or the multilayer input is removed?|[Matched ablations](../results/development/matched_ablation_dev_v1/) · [response diagnostics](../results/diagnostics/)|Hold the Teacher fixed. Compare unknown rejection with the change in ID coverage.|
|Why these loss coefficients and budgets?|[Weight sweep](../results/development/weight_sensitivity_dev_v1/) · [additional folds](../results/development/weight_confirmation_dev_v1/) · [Stage A](../results/development/stagea_budget_dev_v1/) · [Stage B](../results/development/budget_validation_v1/)|Different experiments answer different selection questions. Earlier stages may use earlier loss coefficients.|
|How sensitive is the feature readout?|[Layer counts](../results/development/layer_ablation_v1/) · [normalization and norm controls](../results/development/readout_controls_dev_v1/)|The early depth and normalization checks each cover one Teacher and three folds.|
|Why uniform layer weights?|[Matched five-fold results](../results/development/layer_weight_dev_v1/) · [protocol](../reference/original/supplements/layer_weight_v1/README.md)|Four fusion strategies, two frozen Teachers, five folds, 50 epochs; no new formal test.|
|Does auxiliary diversity help?|[Aux-15](../results/development/aux15_dev_v1/) · [Aux-20](../results/development/aux20_dev_v1/)|Development probes, not additional labels used to train the final model.|
|Are gains robust to the sample-quality rule?|[Quality sensitivity](../results/tables/quality_sensitivity.csv) · [data review](research/AUTOMATIC_DATA_QUALITY_REVIEW_20261119.md)|Nested cohorts, not independent replications.|

## 如何阅读这些结果

正式协议含 36 个已知标签、10 个训练辅助标签和 15 个测试未知标签。阶段 A 用末层表示学习命名，阶段 B 固定命名器，使用 12 层等权特征训练支持头。最高支持分数决定是否拒识，接受后仍输出命名器给出的类别。不能用最高支持通道替换命名结果。

开发实验中的未知标签来自辅助池留出，正式未知标签来自独立的测试角色。完整五折对照中，每折用 8 个辅助标签训练，留出 2 个；部分先导实验只有一个种子或三个折。共享图像和模型的折不能视为独立重复。历史记录中的主模型名称、训练预算和损失系数按各自实验解释，以 [method.json](../configs/method.json) 为正式配置。

诊断表中 `level` 是未知样本 36 个支持 logit 的均值，`peak` 是最大值减均值，二者之和为 `max_logit`。`candidate` 仅改变评分通道，使用命名器候选对应的支持分数。`aligned95` 是开发集按实际覆盖率对齐的描述性比较，不是正式部署阈值。开发宏 FAR 14.29% 与正式宏 FAR 18.92% 对应不同未知集合。

## Reproduce with no photos

Use the [installation instructions](../README.md). The first four commands require no GPU or external weights. The plot script additionally needs Matplotlib and a Chinese font (tested with WenQuanYi Zen Hei).

```bash
python scripts/check_release.py
python scripts/audit_dataset.py
python -m pytest -q
python scripts/replay_results.py
python scripts/plot_results.py
```

The plot script writes PNG and PDF charts to `outputs/plots/`. The [original diagnostic calculation](../reference/analysis/review_dev_1213.py) requires historical development logits, not published here. The released aggregate tables suffice to redraw the charts.

## Source and model boundaries

- [Portable implementation](../src/sumovr/) and [entry points](../scripts/) are the supported public interface. [Research snapshots](../reference/original/) preserve training, evaluation, audit and earlier experimental code. Those programs expect an internal workspace layout, dependencies and hash-locked caches; they are not an independent one-command reproduction. Do not run historical final-evaluation launchers for a score replay.
- [Research notes](research/) record decisions at the indicated dates. Historical instructions and placeholders are not current deployment instructions. [Snapshot provenance](../release/research_index.json) records source and export digests; the [release checksums](../release/SHA256SUMS) cover the public files.
- [Main adapters](../checkpoints/weights_index.json) include the naming and detection heads plus LoRA. [Controls](../checkpoints/controls_index.json) are state dictionaries only. The [external backbone](../checkpoints/README.md) is required for image inference. No original images, feature caches, third-party papers or unpublished manuscript drafts are included.
