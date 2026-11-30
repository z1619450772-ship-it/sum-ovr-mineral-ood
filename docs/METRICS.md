# Metric definitions

All detector scores are oriented **higher = known-like**. Each detector/Teacher has its own threshold, the linear5th percentile of Threshold-ID scores for95% target overall acceptance. The empirical target is not a per-class guarantee; actual Test-ID acceptance is measured independently. Accept when `score >= threshold`.

- **Macro FAR:** mean over15 unknown labels of the fraction accepted. This avoids Calcite's image frequency dominating the main rejection result.
- **Micro FAR:** fraction accepted over all unknown images at their observed frequencies.
- **Macro AUROC:** each unknown label is separately compared with the same complete Test-ID distribution using known-like scores; average these AUROCs. ID classes are not additionally balanced in this definition.
- **FPR95 / `fpr_id_at_ood95`:** treat OOD as positive using negated known-like score; take the empirical ID false rejection when OOD detection first reaches at least95%. This is a curve diagnostic, not fixed-threshold FAR.
- **`macro_far_at_id95_roc`:** the opposite-positive ROC diagnostic, matching known Test-ID acceptance at95% for each unknown label, then averaging unknown FAR. It is not used to change deployment thresholds.
- **K+1 macro F1:**36 known outputs plus one merged unknown output. A known image rejected is assigned unknown; an unknown image accepted is assigned the common Teacher's predicted known label. Average F1 over all37 outputs, including zero-count/error cases as defined in the code.
- **OSCR:** integrate correctly named-and-accepted ID rate against accepted OOD rate over score thresholds, grouping tied scores. It is pooled by image, unlike macro FAR.
- **ID acceptance:** all accepted known images, including accepted but misnamed examples.
- **Tail correct-and-accepted:** sort36 known labels by Train-ID count/name and take the12 smallest; compute each label's correctly named-and-accepted fraction, then average. Tail acceptance alone includes wrong names and is a different measure.

Formal means/SD describe the two existing Teacher seeds. Cross-backbone domain rows have one seed and noSD. Original, strict-with-fixed-threshold and strict-with-ID-recalibration scenarios are related cohorts, not independent repeats. The stored paired conditional intervals fix models, thresholds and current unknown labels and resample filename-derived groups within classes; they do not certify physical specimens or generalization.
