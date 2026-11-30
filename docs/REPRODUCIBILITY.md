# Reproducibility levels

## A. Result arithmetic: fully included

The original114 condition records and42 supplemental records are retained. The package includes15 numeric NPZ packs: original3 systems/seeds ×3 roles, plus2 supplemental Teachers ×3 roles. These are predictions/scores, not image embeddings. They contain no images or optimizer states. Thresholds and strict-cohort membership are fixed.

Run `python scripts/replay_results.py`. It checks sample identity/order against the manifest, recomputes scalar metrics per condition and checks every mean/sample-SD in87 method/scenario groups. Replay uses ID-positive known scores for AUROC and OOD-positive negated known scores for FPR95. K+1 F1 merges unknowns into one output; OSCR counts correctly named accepted ID. Native OCSVM decisions preserve the original strictly-positive threshold. No new score/threshold/model is fitted.

## B. Final model inference: included adapters plus external backbone

Small adapter bundles contain only project-trained LoRA, Teacher and final detector tensors, labels and exact thresholds. They are loaded with `weights_only=True`. Acquire the external original DINOv2-B/14 pretrained weights under upstream terms and check its recordedSHA. Run `scripts/predict.py` on a caller-provided image or synthetic fixture. No evaluation images or implicit downloads are used.

## C. Stage-B retraining: portable driver, original data needed

After obtaining authorized image copies, first run the optional byte audit. Extract each seed's frozen training features, preserving the published order:

```bash
python scripts/extract_features.py --data-root /path/to/images \
  --adapter checkpoints/adapters/seed2027.pt --backbone-weights /path/to/dinov2_vitb14_pretrain.pth \
  --role train_id --output outputs/seed2027/train_id.npz --device cuda
python scripts/extract_features.py --data-root /path/to/images \
  --adapter checkpoints/adapters/seed2027.pt --backbone-weights /path/to/dinov2_vitb14_pretrain.pth \
  --role train_aux --output outputs/seed2027/train_aux.npz --device cuda
python scripts/train_head.py --train-id outputs/seed2027/train_id.npz \
  --train-aux outputs/seed2027/train_aux.npz --adapter checkpoints/adapters/seed2027.pt \
  --output outputs/seed2027/retrained_head --device cuda
```

The script checks training roles, labels and order, copies the Teacher initialization, and uses the original deterministic ID/Aux stream. It never automatically calibrates or evaluates formal test sets. Fresh stage-B retraining with this portable driver has not been run on the full dataset during package preparation; synthetic equality checks are not a new full-training reproduction. A new tensor hash is not automatically a new scientific result. Preserve the published thresholds and original results.

## D. Stage A: historical source and specification, not a new portable one-click claim

The original LoRA training and augmentation sources are preserved under `reference/original/scripts/`; method settings and existing adapters are provided. Historical orchestration depends on its original experiment archive. This artifact does not claim a newly verified from-scratch Stage-A run or a full end-to-end reproduction of Energy/ImOOD. Completing that portability task is separate from metric replay and requires data access and a newly audited driver.

## Randomness and environment

Teacher seeds2027/3407 are the two representation-training realizations. Head-stream seed3407 is distinct. SD across two Teachers is descriptive, not a confidence interval over galleries or training populations. Five development folds overlap. `environment-tested.txt` records the observed research versions; select hardware-appropriate Torch wheels explicitly. The manual GitHub workflow uses CPU and does not train a backbone or download pretrained weights.
