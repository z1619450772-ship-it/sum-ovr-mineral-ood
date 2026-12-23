"""Curate numeric development scores from the private research tree. No images or paths exported."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

RUNS = ("weight_sensitivity_dev_v1/aaf53d1231f9cab8",
        "weight_confirmation_dev_v1/ea61edd823a2d5eb")
MATCHED = "matched_ablation_dev_v1/11a97e145d3662e6"
LOSSES = ("ovr_abs020_uni050", "ovr_abs020_uni100", "ovr_abs040_uni050")


def export(project, out):
    out.mkdir(exist_ok=True, parents=True)
    for seed in (2027, 3407):
        bundle = {}
        for fold in range(1, 6):
            prefix = f"fold{fold}_"
            for arm in (*LOSSES, "equal_complete_uni100"):
                run = MATCHED if arm == "equal_complete_uni100" else RUNS[int(fold > 3)]
                path = project / "results" / run / f"seed{seed}/fold{fold}" / arm / "dev_scores.npz"
                if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
                    raise ValueError(f"Unverified: {path.name}")
                with np.load(path, allow_pickle=False) as data:
                    for role in ("dev_threshold", "dev_id", "dev_ood"):
                        scores = data[role+"_ovr_scores"]
                        if not np.isfinite(scores).all():
                            raise ValueError("Invalid support scores")
                        if arm == LOSSES[0]:
                            if role == "dev_ood":
                                bundle[prefix+"ood_group"] = np.unique(data[role+"_names"], return_inverse=True)[1].astype("int8")
                            if role == "dev_id":
                                bundle[prefix+"id_labels"] = data[role+"_labels"].astype("int16")
                                bundle[prefix+"correct"] = data[role+"_labels"] == data[role+"_prediction"]
                            bundle[prefix+role+"_order"] = data[role+"_paths"]
                        if not np.array_equal(bundle[prefix+role+"_order"], data[role+"_paths"]):
                            raise ValueError("Inconsistent sample order")
                        if role == "dev_id" and not np.array_equal(bundle[prefix+"correct"], data[role+"_labels"] == data[role+"_prediction"]):
                            raise ValueError("Inconsistent predictions")
                        if arm == "equal_complete_uni100":
                            z = data[role+"_logits"].astype(float)
                            pred = data[role+"_prediction"]
                            bundle[prefix+"candidate_"+role] = 1/(1+np.exp(-z[np.arange(len(pred)),pred]))
                            np.testing.assert_allclose(scores, bundle[prefix+LOSSES[1]+"_"+role], atol=1e-7, rtol=0)
                        else:
                            bundle[prefix+arm+"_"+role] = scores
            for role in ("dev_threshold", "dev_id", "dev_ood"):
                del bundle[prefix+role+"_order"]
        if any(a.dtype.kind not in "bif" for a in bundle.values()):
            raise ValueError("Only numeric arrays are allowed")
        np.savez_compressed(out/f"seed{seed}.npz", **bundle)
    source = project/"paper/results_for_manuscript_20261119/tables/D18.csv"
    with source.open(encoding="utf-8-sig") as f:
        cases = [r for r in csv.DictReader(f) if r["label"] == "Barite" and r["fold"] == "fold1"]
    fields = ["teacher_seed","fold","outcome_group","label","teacher","expert","final_output",
              "score","threshold","max_logit","bias"] + [f"layer{i:02d}_logit_contribution" for i in range(1,13)]
    with (out/"barite.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.project, args.out)
