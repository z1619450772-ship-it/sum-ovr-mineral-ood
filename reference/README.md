# Research implementation provenance

`original/` preserves research sources in their original directory structure. The initial method subset below is recorded in `release/source_provenance.json`; the expanded snapshot and development tables are indexed in [research_index.json](../release/research_index.json). Python and shell snapshots retain source bytes. Historical documentation uses placeholders for absolute workspace paths. See the [experiment map](../docs/EXPERIMENTS.md) before interpreting earlier configurations. Historical scripts require local data, caches, manifests and run locks that are not bundled here.

|Research source|Portable implementation/use|
|---|---|
|`src/mineral_ftof/lora.py`|Copied unchanged to `src/sumovr/lora.py`|
|`src/mineral_ftof/ovr.py`|Weighted positive/hardest-negative formula; value/gradient equality tests|
|`supplements/sumovr_boundary_v1/method.py`|Auxiliary reduction, uniform target and class-balanced sampling references|
|`supplements/weight_sensitivity_v1/weight_method.py`|Current weight application and OE/control separation|
|`supplements/xmix_v1/xmix_method.py`|Selected LayerCapture, mix and fixed-expert contribution function bodies|
|`src/mineral_ftof/submission_eval.py`|Selected OSCR/FPR/evaluate function bodies used for portable replay|
|`supplements/strong_baselines_v1/baseline_methods.py`|Exact local Energy/BinDisc/ImOOD adaptation objectives|
|`scripts/sumovr_training.py`|Historical Stage-A training source|
|`scripts/run_ovr_formal.py`|Historical image augmentation/setup reference|

Historical constants and auxiliary coefficient0.5 may appear in older snapshot defaults. They are retained for provenance, not redefined as the current main configuration. The current main values are0.2/1.0, equal12,50 epochs, as specified in `configs/method.json` and the exported adapters.

These snapshots may import original-workflow modules that are not included. They are **not the recommended runnable entry points**. Use `src/sumovr/` and `scripts/` for the reviewed portable interface. Stage-A full historical orchestration is not newly claimed to be portable or retrained here. Selection of source-identical function bodies is documented separately from fresh wrapper code, so packaging is not represented as a new model result.
