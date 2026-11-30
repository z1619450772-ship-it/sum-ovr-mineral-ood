# Method and implementation choices

## Naming versus acceptance

The original DINOv2-B/14 Teacher predicts one of36 known catalog labels from its final CLS vector. A separate36-output linear OvR head estimates support on a fused representation. If maximum sigmoid support is at least its fixed ID-only-calibrated threshold, return the Teacher name; otherwise return unknown. The strongest expert can disagree with the naming head and does not replace it.

## Frozen representation and equal layer readout

The12 encoder blocks are observed after the same final LayerNorm. For normalized layer CLS vectors `u_l` and the original final-layer norm `r`, use `e = (r/12) * sum_l u_l`. All outputs remain768-dimensional. Unit normalization prevents raw layer magnitude alone from dominating. Fixed equal coefficients avoid fitting extra layer weights on a small auxiliary development pool. This is a design supported by controlled results, not a universal optimality claim; the old single-Teacher9/12-layer comparison was close.

The final fused vector's norm need not equal `r`. Fixed-expert terms `C_l=(r/12) w_c^T u_l` plus bias reconstruct that expert's logit. This is exact score arithmetic, not a causal attribution to color, cleavage or crystal structure, and not a counterfactual after deleting layers.

## Stage A

Freeze the pretrained backbone and adapt Q/V projections in blocks9–12 using LoRA rank16, alpha16, dropout0.05. Train the768→36 Teacher jointly with LoRA on Train-ID using inverse-square-root class-weighted CE. Both existing Teacher seeds2027/3407 used an8-epoch budget and selected epoch7 on Calibration-ID macro accuracy. LoRA/Teacher learning rates were0.0002/0.001, batch64, AdamW weight decay0.01, one warmup epoch plus cosine decay, mixed precision and gradient clip1.0. This was checkpoint selection, not early stopping.

## Stage B

Freeze the backbone, LoRA and Teacher. Initialize the linear OvR head from the Teacher. Use AdamW lr0.001/weight_decay0.01, FP32, ID/Aux nominal batch256 each, class-balanced Aux sampling with replacement, head-stream seed3407, fixed50 epochs.

`L_ID = weighted_mean[softplus(-z_y) + softplus(max_{c!=y} z_c)]`.

`L_abs = mean_Aux sum_c softplus(z_c)`.

`L_uni = -mean_Aux sum_c (1/36) log softmax(z)_c`.

`L = L_ID + 0.2 L_abs + 1.0 L_uni`.

The absolute term is a **class sum**, not a class mean. The uniform term suppresses relative preference; it cannot independently ensure low absolute known support. Equal high logits can be uniform under softmax and still have large sigmoid support. Original ID-only, uniform-only and absolute-only controls are retained.

## Comparators

Energy-bounded contains a squared-hinge energy training penalty; it is distinct from scoring an OE-trained head with Energy. BinDisc is a separate scalar detector, not a37th mineral class. MLP-BinDisc has768→36→ReLU→1 detection parameters27,721, close to OvR27,684. ImOOD uses the documented long-tail prior/training correction adaptation. All four strong comparators share frozen representations, complete10-class Aux, common naming and50-epoch head budgets. Their exact local objectives are archived in `reference/original/supplements/strong_baselines_v1/baseline_methods.py`; no full end-to-end original-paper reproduction is claimed.
