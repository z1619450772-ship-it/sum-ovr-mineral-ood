# Reviewer guide

See the [experiment map](EXPERIMENTS.md) for links to paired ablations, training budgets, control weights and plotting commands. The December supplement leaves the original test scores intact.

## Suggested review order

1. Read the main table in the README and the full 15-row `results/tables/main_comparison.csv`. Inspect `all_methods_original.csv` for all 29 detector/score definitions, including controls and domain-system variants.
2. Run `python scripts/check_release.py`. This checks package hashes, a conservative20MiB per-file policy, prohibited file types, and known secret/private-host patterns. It does not prove data ownership or absence of every possible secret.
3. Run `python scripts/audit_dataset.py` to check the167,637-entry manifest and36/10/15 role labels. Add `--data-root ...` only if you have authorized local copies and want byte-level comparison.
4. Run `python -m pytest -q` to check the portable losses and gradients against selected original research functions, feature arithmetic, candidate/expert separation, adapters and table aggregates.
5. Run `python scripts/replay_results.py --output outputs/replay_audit.json`. It recomputes all156 conditions from stored score arrays using the fixed thresholds, without a backbone or images, and verifies87 aggregate groups.
6. For model inspection, acquire the upstream pretrained backbone separately and run `scripts/predict.py` with an included small adapter and your own image. The supplied synthetic option is an execution check only.

## Evidence map

|Question|Evidence|
|---|---|
|Does the method beat only weak baselines?|Energy-bounded/BinDisc/MLP/ImOOD adaptation rows and per-seed records|
|Is the difference just a stricter operating point?|ID acceptance and ROC-matched-ID95 macro FAR, reported separately|
|What supports equal multi-layer readout?|Original last/equal controlled ablations, development layer sensitivity, implementation map|
|Are absolute and relative terms both necessary?|ID-only / uniform-only / absolute-only / joint controls; negative uniform-only result preserved|
|Does a larger detector explain the benefit?|Capacity-matched MLP comparison, with loss differences disclosed|
|Is the result free of long-tail costs?|Tail acceptance and correct-and-accepted, including Energy/prior-normalization advantages|
|Does extra head training change the conclusion?|Paired50/75/100 development budgets; not formal-test epoch selection|
|Is there a geological explanation?|Actual catalog-label confusion/risk; score decomposition is not chemical causation|

## Limits of the review package

Metric replay verifies consistency with saved predictions, not independence of the underlying test collection. A package hash shows unchanged bytes, not correct mineral identification, permission or specimen independence. Stage-A training metadata/source are supplied, but a newly verified portable one-command from-scratch training workflow remains outside this release. Full third-party end-to-end method reproductions and independent-source validation are not claimed.

The private repository URL alone does not give reviewers access. Arrange access through the journal-approved mechanism. For double-anonymous review, use a separately prepared anonymous artifact rather than assuming this identified GitHub account is anonymous.
