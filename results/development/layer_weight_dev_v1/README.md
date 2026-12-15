# Matched layer fusion comparison

Development only. The two Teachers (2027 and 3407) each use five held-out auxiliary-label pairs. The ten paired settings share photos and are not ten independent replications. The 40 stage-B fits use the same 50 epochs, per-fold sample orders, detector initialization and auxiliary coefficients (0.2, 1.0). No formal images, test scores or deployment thresholds were used here.

|Fusion|Macro FAR ↓|FAR at aligned ID95 ↓|Macro AUROC ↑|ID acceptance|Tail correct & accepted|
|---|---:|---:|---:|---:|---:|
|Last nine, equal|14.56|16.51|96.60|93.89|76.34|
|Train-ID variance|18.47|20.70|95.76|93.91|76.21|
|Global learned weights|15.12|17.37|96.50|93.76|75.87|
|All twelve, equal|14.28|16.42|96.66|93.81|76.18|

Table entries are percentages. The actual ID acceptance uses thresholds set on the development calibration subset. Aligned ID95 is an offline comparison on evaluation scores, not a new threshold for deployment. Equal-12 has lower FAR than learned weights in 9/10 pairs. The aligned difference between last nine and all twelve is only 0.09 percentage points on average and changes direction across seeds. These results support the simpler fixed rule, not unique optimality.

- [cells.csv](cells.csv): 40 fits with rates as fractions and the final coefficients w1 to w12. [summary.csv](summary.csv): equal mean across settings.
- [paired_delta_pp.csv](paired_delta_pp.csv): alternative minus equal-12, in percentage points. Negative FAR differences favor the alternative.
- Each seed/fold directory contains the 50-epoch learned coefficient trace. A global softmax over twelve initially zero scalars is optimized with the detector. Variance weights instead use the sum of channel variances of each unit-normalized Train-ID CLS vector.
- The original development FAR (14.2894%) and this paired refit (14.2814%) differ by 0.008 percentage points. Use this run's equal-12 baseline for paired comparisons. Neither number replaces the formal 18.92%.

See the [source](../../../reference/original/supplements/layer_weight_v1/) and [snapshot manifest](../../../release/research_index.json). Only derived numerical tables are released here.
