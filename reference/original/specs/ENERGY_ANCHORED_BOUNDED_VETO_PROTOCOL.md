# Energy-Anchored Bounded Veto (EABV) pilot

## Status and question

This protocol is frozen before inspecting EABV results. Fold1 is a consumed
development fold, `Test_OOD` is forbidden, and this is a zero-training pilot.
The question is whether an interpretable auxiliary veto can improve the fixed
ID-only Energy operating point without the threshold relaxation observed in
the earlier rethresholded three-branch fusion.

## Evidence-derived hypothesis

OE-HACM plus predicted-class deep kNN improved Energy on Fold1 and Fold2 but
transferred negatively on Fold3. The earlier three-branch minimum was not a
true safeguard because calibrating its final score back to 95% Threshold-ID
acceptance could reaccept samples rejected by Energy. EABV therefore keeps the
Energy rejection boundary fixed and spends a predeclared one-percentage-point
Threshold-ID budget on an auxiliary veto.

## Frozen pilot method

1. Use the paired ID-only and OE=3 DINOv2-B/14 + LoRA checkpoints.
2. Reproduce the ID-only Energy threshold using Threshold-ID only and convert
   it to a calibrated signed margin without changing any raw decision.
3. Form auxiliary ID evidence as the minimum of (a) OE Teacher-aligned HACM
   evidence and (b) predicted-class cosine similarity to the 50th neighbor in
   a deterministic Train-ID memory capped at 1000 images per class.
4. Fit the auxiliary veto threshold on Threshold-ID only, targeting 94% total
   ID acceptance. Keep the Energy margin and final zero threshold fixed.
5. The final margin is `min(Energy margin, auxiliary score - veto threshold)`.
   Thus every accepted sample must also be accepted by Energy. At the frozen
   operating point, per-OOD-class FAR and macro FAR cannot increase.
6. Accepted known labels come from the ID-only Teacher. Each sample records the
   limiting main branch; the auxiliary branch additionally records whether
   HACM or local kNN was weaker and its nearest Train-ID exemplar.

No Train-Aux, Test-ID, development OOD, or `Test_OOD` value fits the threshold.
The one-percent veto budget, k=50, memory cap, minimum composition, and gate
are not tuned after reading this pilot.

## Frozen Fold1 gate

Against ID-only Energy, EABV must reduce macro FAR by at least 1.00 percentage
point, not reduce macro AUROC, not increase FPR95, keep macro K+1 F1 within
0.50 percentage point, retain 93.5--94.5% Threshold-ID acceptance, and pass
the exact accepted-set subset assertions. Only a pass permits unchanged
Fold2/Fold3 execution. A failure rejects this exact candidate.

## Literature basis and novelty boundary

- Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020:
  https://proceedings.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html
- Hendrycks et al., *Deep Anomaly Detection with Outlier Exposure*, ICLR 2019:
  https://openreview.net/forum?id=HyxCxhRcY7
- Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*,
  ICML 2022: https://proceedings.mlr.press/v162/sun22d.html

Energy, OE, and deep kNN are established. The contribution tested here is a
mineral-specific risk-control composition: a fixed global Energy anchor plus
a class-conditional exposure/local-manifold veto with sample-level evidence.
It is not claimed as a new universal OOD theory, and nearest visual similarity
must not be interpreted as identical mineral chemistry.
