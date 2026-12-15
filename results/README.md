# Results index

In the formal tables, rates are fractions; multiply by 100 for percentages or percentage-point differences. The manuscript TeX table displays percentages. Undefined single-seed SD/conditional errors remain blank rather than being replaced by zero.

The December update adds [28 development experiment directories](development/) and [four figure/diagnostic tables](diagnostics/). See the [experiment map](../docs/EXPERIMENTS.md) for provenance, measurement units and the distinction between development and formal comparisons. Logits, counts and coefficients are not percentages. The [layer-weight comparison](development/layer_weight_dev_v1/) reports rates as fractions and paired differences in percentage points.

|File|Scope|
|---|---|
|`tables/main_comparison.csv`|15 same-DINO classic/OE/strong/proposed methods, original cohort|
|`tables/all_methods_original.csv`|29 detector/score definitions, including controls and domain/native variants|
|`tables/per_seed_original.csv`|52 method×seed conditions on the original cohort|
|`tables/all_conditions.csv`|All156 conditions across original and2 strict-cohort scenarios|
|`tables/score_sensitivity.csv`|All7 new score definitions across3 scenarios, including prior normalization|
|`tables/quality_sensitivity.csv`|Primary new controls, matchedOE and main method across3 scenarios|
|`tables/conditional_far_intervals.csv`|8 fixed-model, class-stratified filename-group paired intervals|
|`tables/paired_effects.csv`|42 supplemental method/seed/scenario differences versus original main|
|`tables/per_class.csv`|7956 original and supplemental class-level records|
|`tables/development_summary.csv`|Complete50-epoch strong-control development summary, not formal testing|
|`tables/budget_summary.csv`|Paired development budgets50/75/100, all retained|
|`tables/development_conditions.csv`|260 development conditions|
|`tables/budget_conditions.csv`|240 continued-budget development conditions|
|`tables/training_tail_diagnostics.csv`|32 loss-component diagnostics for8 formal heads|

`metrics/combined_per_seed_metrics.csv` and `combined_summary.csv` are byte-identical copied result records. `metrics/original_per_seed_metrics.csv` retains the old114 records; tests check every old field remains unchanged in the combined table. `scores/` contains the fixed numeric evidence needed to replay the formal tables, not additional independent testing.

`manuscript_tables.xlsx` provides the same table organization in a workbook, and `main_comparison.tex` is a draft table source. They are writing aids, not a claim that the current manuscript Word/PDF has already incorporated these controls.

Do not compare development14.29% FAR directly with formal18.92% FAR as a gain or degradation: auxiliary labels, held-out unknown classes and sample composition differ. Strict quality scenarios are related subsamples, not independent test galleries. The domain ResNet/OCSVM comparison is cross-backbone and single-seed; it does not establish the original domain paper's invalidity.
