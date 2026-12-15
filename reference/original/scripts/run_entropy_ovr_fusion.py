#!/usr/bin/env python
"""Preregistered zero-training OE Negative-Entropy--OvR fusion evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, read_manifest
from mineral_ftof.fusion import (
    calibrated_boundary_margin,
    conjunctive_fusion,
    ecdf_fusion,
    empirical_id_cdf,
    entropy_expert_gate,
    four_metric_reference_gate,
    global_conditional_fusion,
    hierarchical_predicted_class_id_cdf,
    predicted_class_id_cdf,
    material_improvement_gate,
)
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits, negative_entropy_score
from mineral_ftof.ovr import OVRHead, ovr_score, teacher_aligned_ovr_score

from run_pilot import extract, make_extractor


PRIMARY_ALPHA = 0.25
PROTOCOL_NAME = "oe-entropy-ovr-ecdf-fusion-v1"
REFERENCE_METHOD = "dual_ecdf_a0.25"
ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")


def select_role(rows, role):
    return [row for row in rows if row["role"] == role]


def score_bundle(calibration, role_values):
    return {
        role: empirical_id_cdf(calibration, values)
        for role, values in role_values.items()
    }


def write_evidence(
    path,
    arrays,
    classes,
    teacher_predictions,
    ovr_logits,
    raw_entropy,
    entropy_quantiles,
    ovr_quantiles,
    fused_scores,
    threshold,
    fusion_rule,
    fusion_parameters=None,
    diagnostic_scores=None,
):
    fields = (
        "role",
        "path",
        "true_group",
        "teacher_class",
        "top_known_expert",
        "class_reference_count",
        "class_reference_source",
        "class_boundary_quantile",
        "fusion_rule",
        "limiting_evidence",
        "negative_entropy_raw",
        "entropy_id_quantile",
        "ovr_evidence",
        "teacher_aligned_ovr_evidence",
        "expert_agrees_teacher",
        "ovr_id_quantile",
        "entropy_contribution",
        "expert_contribution",
        "fusion_intercept",
        "global_eef_score",
        "classconditional_score",
        "global_contribution",
        "classconditional_contribution",
        "fused_id_score",
        "threshold",
        "accepted_as_id",
        "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            evidence = torch.sigmoid(torch.as_tensor(ovr_logits[role])).numpy()
            experts = evidence.argmax(axis=1)
            for index in range(len(evidence)):
                accepted = bool(fused_scores[role][index] >= threshold)
                teacher_class = classes[int(teacher_predictions[role][index])]
                entropy_q = float(entropy_quantiles[role][index])
                expert_q = float(ovr_quantiles[role][index])
                class_count = ""
                class_source = ""
                class_boundary = ""
                global_eef_score = ""
                classconditional_score = ""
                global_contribution = ""
                classconditional_contribution = ""
                if fusion_rule == "minimum":
                    entropy_contribution = entropy_q
                    expert_contribution = expert_q
                    limiting = "entropy" if entropy_q <= expert_q else "ovr"
                    intercept = 0.0
                elif fusion_rule == "logistic":
                    coefficients = fusion_parameters["coefficients"]
                    entropy_contribution = coefficients[0] * entropy_q
                    expert_contribution = coefficients[1] * expert_q
                    limiting = (
                        "entropy"
                        if entropy_contribution <= expert_contribution
                        else "ovr"
                    )
                    intercept = fusion_parameters["intercept"]
                elif fusion_rule == "aligned":
                    entropy_contribution = (1.0 - PRIMARY_ALPHA) * entropy_q
                    expert_contribution = PRIMARY_ALPHA * expert_q
                    limiting = "teacher_aligned_ovr"
                    intercept = 0.0
                elif fusion_rule in {"alignedoperating", "hierarchicalaligned", "alignedmargin"}:
                    entropy_contribution = 0.0
                    expert_contribution = expert_q
                    limiting = (
                        "hierarchical_teacher_aligned_percentile"
                        if fusion_rule in {"hierarchicalaligned", "alignedmargin"}
                        else "teacher_aligned_predicted_class_percentile"
                    )
                    intercept = 0.0
                    prediction = int(teacher_predictions[role][index])
                    class_count = fusion_parameters["class_reference_counts"][
                        str(prediction)
                    ]
                    if fusion_rule in {"hierarchicalaligned", "alignedmargin"}:
                        class_source = fusion_parameters["class_reference_metadata"][
                            str(prediction)
                        ]["source"]
                    else:
                        class_source = "pooled_id"
                    if fusion_rule == "alignedmargin":
                        class_boundary = fusion_parameters["class_boundary_quantiles"][
                            str(prediction)
                        ]
                        classconditional_score = float(
                            diagnostic_scores["conditional"][role][index]
                        )
                        expert_contribution = classconditional_score
                        limiting = "teacher_aligned_calibrated_margin"
                    else:
                        classconditional_score = float(fused_scores[role][index])
                elif fusion_rule in {"classconditional", "globalconditional", "operatingconditional", "pooledoperating"}:
                    entropy_contribution = (1.0 - PRIMARY_ALPHA) * entropy_q
                    expert_contribution = PRIMARY_ALPHA * expert_q
                    limiting = "class_conditional_percentile"
                    intercept = 0.0
                    prediction = int(teacher_predictions[role][index])
                    class_count = fusion_parameters["class_reference_counts"][
                        str(prediction)
                    ]
                    if fusion_rule == "globalconditional":
                        global_eef_score = float(
                            diagnostic_scores["global"][role][index]
                        )
                        classconditional_score = float(
                            diagnostic_scores["conditional"][role][index]
                        )
                        global_contribution = 0.5 * global_eef_score
                        classconditional_contribution = 0.5 * classconditional_score
                        limiting = "global_conditional_equal_weight"
                else:
                    entropy_contribution = (1.0 - PRIMARY_ALPHA) * entropy_q
                    expert_contribution = PRIMARY_ALPHA * expert_q
                    limiting = "weighted_average"
                    intercept = 0.0
                writer.writerow(
                    {
                        "role": role,
                        "path": arrays[role]["paths"][index],
                        "true_group": arrays[role]["names"][index],
                        "teacher_class": teacher_class,
                        "top_known_expert": classes[int(experts[index])],
                        "fusion_rule": fusion_rule,
                        "limiting_evidence": limiting,
                        "class_reference_count": class_count,
                        "class_reference_source": class_source,
                        "class_boundary_quantile": class_boundary,
                        "negative_entropy_raw": float(raw_entropy[role][index]),
                        "entropy_id_quantile": entropy_q,
                        "ovr_evidence": float(evidence[index, experts[index]]),
                        "teacher_aligned_ovr_evidence": float(
                            evidence[index, int(teacher_predictions[role][index])]
                        ),
                        "expert_agrees_teacher": bool(
                            experts[index] == teacher_predictions[role][index]
                        ),
                        "ovr_id_quantile": expert_q,
                        "entropy_contribution": entropy_contribution,
                        "expert_contribution": expert_contribution,
                        "fusion_intercept": intercept,
                        "global_eef_score": global_eef_score,
                        "classconditional_score": classconditional_score,
                        "global_contribution": global_contribution,
                        "classconditional_contribution": classconditional_contribution,
                        "fused_id_score": float(fused_scores[role][index]),
                        "threshold": float(threshold),
                        "accepted_as_id": accepted,
                        "final_prediction": teacher_class if accepted else "unknown",
                    }
                )


def load_reference(path, fold, seed):
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    if config.get("fold") != fold or int(config.get("seed", -1)) != int(seed):
        raise RuntimeError("Historical reference fold/seed differs from checkpoint")
    if REFERENCE_METHOD not in payload.get("methods", {}):
        raise RuntimeError(f"Reference lacks method {REFERENCE_METHOD}")
    return payload["methods"][REFERENCE_METHOD]

def load_named_reference(path, fold, seed, method):
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    if config.get("fold") != fold or int(config.get("seed", -1)) != int(seed):
        raise RuntimeError("Named reference fold/seed differs from checkpoint")
    if method not in payload.get("methods", {}):
        raise RuntimeError(f"Named reference lacks method {method}")
    return payload["methods"][method]



def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Audited zero-training OE Entropy--OvR fusion"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path)
    parser.add_argument("--oe-reference-metrics", type=Path)
    parser.add_argument(
        "--fusion-rule",
        choices=("weighted", "minimum", "logistic", "classconditional", "globalconditional", "operatingconditional", "pooledoperating", "aligned", "alignedoperating", "hierarchicalaligned", "alignedmargin"),
        default="weighted",
    )
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument(
        "--output-root", type=Path, default=project / "results/archive_dev_v22/results_entropy_fusion"
    )
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--allow-final-test-ood",
        action="store_true",
        help=(
            "Allow Test_OOD rows only in the ood_test role for the final "
            "all-36-class held-out evaluation."
        ),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    fold = str(config["fold"])
    seed = int(config["seed"])
    if fold not in {"fold1", "fold2", "fold3"}:
        raise RuntimeError(f"Unsupported checkpoint fold: {fold}")
    if int(config.get("oe_epochs", 0)) <= 0:
        raise RuntimeError("This protocol requires an OE-trained checkpoint")
    final_mode = bool(config.get("final_test_ood_used_once"))
    if final_mode != args.allow_final_test_ood:
        raise RuntimeError(
            "Checkpoint final-Test-OOD mode differs from requested fusion run"
        )
    if not final_mode and config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint does not certify the Test_OOD guard")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 checkpoint is supported")

    protocol_names = {
        "weighted": "ENTROPY_OVR_PROTOCOL.md",
        "minimum": "MIN_FUSION_PROTOCOL.md",
        "classconditional": "CLASS_CONDITIONAL_PROTOCOL.md",
        "globalconditional": "GLOBAL_CONDITIONAL_PROTOCOL.md",
        "logistic": "LOGISTIC_FUSION_PROTOCOL.md",
        "operatingconditional": "OPERATING_CONDITIONAL_PROTOCOL.md",
        "pooledoperating": "POOLED_OPERATING_PROTOCOL.md",
        "aligned": "ALIGNED_OVR_PROTOCOL.md",
        "alignedoperating": "ALIGNED_OPERATING_PROTOCOL.md",
        "hierarchicalaligned": "HIERARCHICAL_ALIGNED_PROTOCOL.md",
        "alignedmargin": "ALIGNED_MARGIN_PROTOCOL.md",
    }
    protocol_path = project / protocol_names[args.fusion_rule]
    if not protocol_path.is_file():
        raise RuntimeError("Frozen protocol document is missing")
    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    actual_manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if actual_manifest_sha != config["manifest_sha256"]:
        raise RuntimeError("Checkpoint and current manifest hashes differ")
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and current DINOv2 weight hashes differ")

    rows = read_manifest(manifest)
    test_ood_paths = [
        row for row in rows if row["relative_path"].startswith("Test_OOD/")
    ]
    if test_ood_paths:
        allowed = final_mode and all(
            row["role"] == "ood_test" for row in test_ood_paths
        )
        if not allowed:
            raise RuntimeError(
                "Forbidden Test_OOD path detected; final held-out evaluation "
                "requires --allow-final-test-ood and ood_test-only placement"
            )
    active_roles = ROLES + (("train_aux",) if args.fusion_rule == "logistic" else ())
    roles = {role: select_role(rows, role) for role in active_roles}
    if any(not role_rows for role_rows in roles.values()):
        raise RuntimeError({role: len(value) for role, value in roles.items()})

    classes = list(checkpoint["classes"])
    manifest_classes = sorted(
        {row["label"] for row in rows if row["role"] == "train_id"}
    )
    if classes != manifest_classes:
        raise RuntimeError("Checkpoint class order differs from locked manifest")

    device = "cuda"
    backbone, transform = make_extractor("dinov2_vitb14", device)
    selected = inject_dinov2_qv_lora(
        backbone,
        last_blocks=4,
        rank=int(config["lora_rank"]),
        alpha=float(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
    )
    if selected != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA blocks: {selected}")
    load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    teacher.load_state_dict(checkpoint["teacher_head"])
    ovr = OVRHead(backbone.num_features, len(classes)).to(device)
    ovr.load_state_dict(checkpoint["ovr_head"])
    backbone.eval()
    teacher.eval()
    ovr.eval()

    arrays = {
        role: extract(
            backbone,
            ManifestImageDataset(args.data_root, role_rows, transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
        for role, role_rows in roles.items()
    }
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in active_roles
    }
    ovr_logits = {
        role: logits(ovr, arrays[role]["features"], device) for role in active_roles
    }
    teacher_predictions = {
        role: teacher_logits[role].argmax(axis=1)
        for role in active_roles
    }
    raw_entropy = {
        role: negative_entropy_score(teacher_logits[role]) for role in active_roles
    }
    raw_ovr_max = {role: ovr_score(ovr_logits[role]) for role in active_roles}
    raw_ovr_aligned = {
        role: teacher_aligned_ovr_score(
            ovr_logits[role], teacher_predictions[role]
        )
        for role in active_roles
    }
    raw_ovr = (
        raw_ovr_aligned
        if args.fusion_rule in {"aligned", "alignedoperating", "hierarchicalaligned", "alignedmargin"}
        else raw_ovr_max
    )
    entropy_q = score_bundle(raw_entropy["calibration_id"], raw_entropy)
    ovr_q = score_bundle(raw_ovr["calibration_id"], raw_ovr)
    fusion_parameters = None
    diagnostic_scores = None
    if args.fusion_rule in {"classconditional", "globalconditional", "operatingconditional", "pooledoperating", "alignedoperating", "hierarchicalaligned", "alignedmargin"}:
        if args.oe_reference_metrics is None:
            raise RuntimeError(
                "Class-conditional protocol requires --oe-reference-metrics"
            )
        base_fused = (
            {role: raw_ovr_aligned[role] for role in ROLES}
            if args.fusion_rule in {"alignedoperating", "hierarchicalaligned", "alignedmargin"}
            else {
                role: ecdf_fusion(ovr_q[role], entropy_q[role], PRIMARY_ALPHA)
                for role in ROLES
            }
        )
        conditional_fused = {}
        if args.fusion_rule in {"hierarchicalaligned", "alignedmargin"}:
            fallback_scores = np.concatenate(
                (base_fused["calibration_id"], base_fused["threshold_id"])
            )
            fallback_predictions = np.concatenate(
                (teacher_predictions["calibration_id"], teacher_predictions["threshold_id"])
            )
            class_metadata = None
            for role in ROLES:
                conditional_fused[role], metadata = hierarchical_predicted_class_id_cdf(
                    base_fused["threshold_id"],
                    teacher_predictions["threshold_id"],
                    fallback_scores,
                    fallback_predictions,
                    base_fused[role],
                    teacher_predictions[role],
                    len(classes),
                    min_count=20,
                )
                class_metadata = metadata
            fusion_parameters = {
                "class_reference_counts": {
                    str(key): value["used_count"]
                    for key, value in class_metadata.items()
                },
                "class_reference_metadata": {
                    str(key): value for key, value in class_metadata.items()
                },
                "minimum_reference_count": 20,
                "class_calibration_reference_role": "threshold_id_then_pooled_id",
            }
            if args.fusion_rule == "alignedmargin":
                raw_operating_threshold = id_threshold(base_fused["threshold_id"])
                class_boundaries, boundary_metadata = hierarchical_predicted_class_id_cdf(
                    base_fused["threshold_id"],
                    teacher_predictions["threshold_id"],
                    fallback_scores,
                    fallback_predictions,
                    np.full(len(classes), raw_operating_threshold, dtype=np.float64),
                    np.arange(len(classes), dtype=np.int64),
                    len(classes),
                    min_count=20,
                )
                if boundary_metadata != class_metadata:
                    raise RuntimeError(
                        "Class references differ between score and boundary mappings"
                    )
                diagnostic_scores = {"conditional": conditional_fused}
                conditional_fused = {
                    role: calibrated_boundary_margin(
                        conditional_fused[role],
                        base_fused[role],
                        teacher_predictions[role],
                        class_boundaries,
                        raw_operating_threshold,
                    )
                    for role in ROLES
                }
                for role in ROLES:
                    if not np.array_equal(
                        conditional_fused[role] >= 0.0,
                        base_fused[role] >= raw_operating_threshold,
                    ):
                        raise RuntimeError(
                            f"Calibrated margin changed the raw operating decision for {role}"
                        )
                fusion_parameters["raw_operating_threshold"] = float(
                    raw_operating_threshold
                )
                fusion_parameters["class_boundary_quantiles"] = {
                    str(index): float(value)
                    for index, value in enumerate(class_boundaries)
                }
        else:
            if args.fusion_rule in {"pooledoperating", "alignedoperating"}:
                reference_role = "calibration_id+threshold_id"
                reference_scores = np.concatenate(
                    (base_fused["calibration_id"], base_fused["threshold_id"])
                )
                reference_predictions = np.concatenate(
                    (teacher_predictions["calibration_id"], teacher_predictions["threshold_id"])
                )
            else:
                reference_role = (
                    "threshold_id"
                    if args.fusion_rule == "operatingconditional"
                    else "calibration_id"
                )
                reference_scores = base_fused[reference_role]
                reference_predictions = teacher_predictions[reference_role]
            class_counts = None
            for role in ROLES:
                conditional_fused[role], counts = predicted_class_id_cdf(
                    reference_scores,
                    reference_predictions,
                    base_fused[role],
                    teacher_predictions[role],
                    len(classes),
                    min_count=20,
                )
                class_counts = counts
            fusion_parameters = {
                "class_reference_counts": {
                    str(key): value for key, value in class_counts.items()
                },
                "minimum_reference_count": 20,
                "class_calibration_reference_role": reference_role,
            }
        if args.fusion_rule == "globalconditional":
            fused = {
                role: global_conditional_fusion(
                    base_fused[role], conditional_fused[role]
                )
                for role in ROLES
            }
            diagnostic_scores = {"global": base_fused, "conditional": conditional_fused}
            primary_name = "oe_eef_globalconditional"
        elif args.fusion_rule == "operatingconditional":
            fused = conditional_fused
            primary_name = "oe_eef_operatingconditional"
        elif args.fusion_rule == "pooledoperating":
            fused = conditional_fused
            primary_name = "oe_eef_pooledoperating"
        elif args.fusion_rule == "alignedoperating":
            fused = conditional_fused
            primary_name = "oe_ovr_aligned_pooled"
        elif args.fusion_rule == "hierarchicalaligned":
            fused = conditional_fused
            primary_name = "oe_ovr_hierarchical_aligned"
        elif args.fusion_rule == "alignedmargin":
            fused = conditional_fused
            primary_name = "oe_ovr_aligned_calibrated_margin"
        else:
            fused = conditional_fused
            primary_name = "oe_eef_classconditional"
    elif args.fusion_rule == "logistic":
        if args.oe_reference_metrics is None:
            raise RuntimeError("Logistic protocol requires --oe-reference-metrics")
        id_features = np.column_stack(
            (entropy_q["calibration_id"], ovr_q["calibration_id"])
        )
        aux_features = np.column_stack(
            (entropy_q["train_aux"], ovr_q["train_aux"])
        )
        fusion_labels = np.concatenate(
            (np.ones(len(id_features)), np.zeros(len(aux_features)))
        )
        fusion_model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        fusion_model.fit(np.vstack((id_features, aux_features)), fusion_labels)
        coefficients = fusion_model.coef_[0].astype(float)
        intercept = float(fusion_model.intercept_[0])
        fusion_parameters = {
            "coefficients": coefficients.tolist(),
            "intercept": intercept,
            "iterations": int(fusion_model.n_iter_[0]),
            "converged": bool(fusion_model.n_iter_[0] < 1000),
            "monotonic_positive": bool(np.all(coefficients > 0.0)),
        }
        fused = {
            role: fusion_model.predict_proba(
                np.column_stack((entropy_q[role], ovr_q[role]))
            )[:, 1]
            for role in ROLES
        }
        primary_name = "oe_aux_logistic_fusion"
    elif args.fusion_rule == "aligned":
        fused = {
            role: ecdf_fusion(ovr_q[role], entropy_q[role], PRIMARY_ALPHA)
            for role in ROLES
        }
        primary_name = "oe_eef_teacher_aligned"
    elif args.fusion_rule == "minimum":
        fused = {
            role: conjunctive_fusion(entropy_q[role], ovr_q[role])
            for role in ROLES
        }
        primary_name = "oe_entropy_ovr_min"
    else:
        fused = {
            role: ecdf_fusion(ovr_q[role], entropy_q[role], PRIMARY_ALPHA)
            for role in ROLES
        }
        primary_name = "oe_eef_ecdf_a0.25"

    tail_counts = {
        name: sum(row["label"] == name for row in rows if row["role"] == "train_id")
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (tail_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    method_scores = {
        "oe_negative_entropy_raw": raw_entropy,
        "oe_ovr_hard_w0p2_raw": raw_ovr_max,
        primary_name: fused,
    }
    if args.fusion_rule in {"aligned", "alignedoperating", "hierarchicalaligned", "alignedmargin"}:
        method_scores["oe_ovr_teacher_aligned_raw"] = raw_ovr_aligned

    metrics = {}
    for name, scores in method_scores.items():
        threshold = (
            0.0
            if args.fusion_rule == "alignedmargin" and name == primary_name
            else id_threshold(scores["threshold_id"])
        )
        metrics[name] = evaluate_method(
            name,
            scores["threshold_id"],
            scores["test_id"],
            scores["ood_test"],
            arrays["ood_test"]["names"],
            arrays["test_id"]["labels"],
            teacher_predictions["test_id"],
            teacher_predictions["ood_test"],
            threshold,
            classes,
            tail_classes,
        )

    endpoint_gate = entropy_expert_gate(
        metrics[primary_name],
        metrics["oe_negative_entropy_raw"],
        metrics["oe_ovr_hard_w0p2_raw"],
    )
    reference_gate = None
    reference_path = None
    if args.reference_metrics is not None:
        reference_path = args.reference_metrics.resolve()
        reference = load_reference(reference_path, fold, seed)
        reference_gate = four_metric_reference_gate(metrics[primary_name], reference)
    oe_reference_gate = None
    oe_reference_path = None
    if args.oe_reference_metrics is not None:
        oe_reference_path = args.oe_reference_metrics.resolve()
        oe_reference = load_named_reference(
            oe_reference_path, fold, seed, "oe_eef_ecdf_a0.25"
        )
        oe_reference_gate = material_improvement_gate(
            metrics[primary_name], oe_reference
        )
        if args.fusion_rule == "alignedmargin":
            f1_not_worse = (
                metrics[primary_name]["macro_f1_k1"]
                >= oe_reference["macro_f1_k1"]
            )
            oe_reference_gate["checks"]["k1_f1_not_worse"] = bool(f1_not_worse)
            oe_reference_gate["passed"] = bool(
                oe_reference_gate["passed"] and f1_not_worse
            )
    if args.fusion_rule == "logistic":
        interpretation_gate = {
            "passed": bool(
                fusion_parameters["converged"]
                and fusion_parameters["monotonic_positive"]
            ),
            "converged": fusion_parameters["converged"],
            "monotonic_positive": fusion_parameters["monotonic_positive"],
        }
    else:
        interpretation_gate = {
            "passed": True,
            "converged": None,
            "monotonic_positive": None,
        }
    endpoint_required = args.fusion_rule not in {"alignedoperating", "hierarchicalaligned", "alignedmargin"}
    overall_passed = (
        (endpoint_gate["passed"] or not endpoint_required)
        and (reference_gate is None or reference_gate["passed"])
        and (oe_reference_gate is None or oe_reference_gate["passed"])
        and interpretation_gate["passed"]
    )

    correlations = {
        role: float(spearmanr(raw_entropy[role], raw_ovr[role]).statistic)
        for role in ROLES
    }
    resolved = {
        "protocol": {
            "weighted": PROTOCOL_NAME,
            "minimum": "oe-entropy-ovr-min-fusion-v2",
            "logistic": "oe-aux-logistic-fusion-v1",
            "classconditional": "oe-eef-classconditional-v1",
            "globalconditional": "oe-eef-globalconditional-v1",
            "operatingconditional": "oe-eef-operatingconditional-v1",
            "pooledoperating": "oe-eef-pooledoperating-v1",
            "aligned": "oe-eef-teacher-aligned-v1",
            "alignedoperating": "oe-ovr-aligned-operating-v1",
            "hierarchicalaligned": "oe-ovr-hierarchical-aligned-v1",
            "alignedmargin": "oe-ovr-aligned-calibrated-margin-v1",
        }[args.fusion_rule],
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "implementation_sha256": {
            "runner": _file_sha256(Path(__file__).resolve()),
            "fusion": _file_sha256(project / "src/mineral_ftof/fusion.py"),
            "metrics": _file_sha256(project / "src/mineral_ftof/metrics.py"),
            "ovr": _file_sha256(project / "src/mineral_ftof/ovr.py"),
        },
        "evidence_level": "consumed development fold; not held-out Test_OOD",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "reference_metrics": str(reference_path) if reference_path else None,
        "reference_sha256": _file_sha256(reference_path) if reference_path else None,
        "oe_reference_metrics": (
            str(oe_reference_path) if oe_reference_path else None
        ),
        "oe_reference_sha256": _file_sha256(oe_reference_path) if oe_reference_path else None,
        "fusion_parameters": fusion_parameters,
        "endpoint_gate_required": args.fusion_rule not in {"alignedoperating", "hierarchicalaligned", "alignedmargin"},
        "fold": fold,
        "seed": seed,
        "manifest_sha256": actual_manifest_sha,
        "fusion_rule": args.fusion_rule,
        "primary_alpha": (
            PRIMARY_ALPHA
            if args.fusion_rule in {"weighted", "classconditional", "globalconditional", "operatingconditional", "pooledoperating", "aligned"} else None
        ),
        "evaluated_alphas": (
            [PRIMARY_ALPHA] if args.fusion_rule in {"weighted", "classconditional", "globalconditional", "operatingconditional", "pooledoperating", "aligned"} else []
        ),
        "alpha_policy": {
            "weighted": "fixed before evaluation; no alpha search",
            "classconditional": "fixed alpha then predicted-class ID ECDF",
            "globalconditional": "fixed alpha, class ID ECDF, then fixed 0.5 global/conditional fusion",
            "minimum": "no alpha exists",
            "operatingconditional": "fixed alpha then predicted-class Threshold-ID ECDF",
            "pooledoperating": "fixed alpha then pooled Calibration-ID/Threshold-ID predicted-class ECDF",
            "logistic": "two coefficients learned on Calibration-ID/Train-Aux only",
            "aligned": "fixed alpha with teacher-predicted-class OVR evidence",
            "alignedoperating": "no alpha; pooled-ID predicted-class ECDF of teacher-aligned OVR",
            "hierarchicalaligned": "no alpha; Threshold-ID class ECDF with pooled-ID sparse fallback",
            "alignedmargin": "no alpha; hierarchical aligned ECDF minus mapped raw ID boundary",
        }[args.fusion_rule],
        "calibration_rule": (
            "pooled Calibration-ID and Threshold-ID predicted-class ECDF of teacher-aligned OVR"
            if args.fusion_rule == "alignedoperating"
            else (
                "Threshold-ID predicted-class ECDF with pooled-ID sparse fallback"
                if args.fusion_rule in {"hierarchicalaligned", "alignedmargin"}
                else "component empirical CDFs fit on Calibration-ID only"
            )
        ),
        "threshold_rule": (
            "fixed zero calibrated-margin threshold derived from raw Threshold-ID 5th percentile"
            if args.fusion_rule == "alignedmargin"
            else "5th percentile of Threshold-ID score per method"
        ),
        "forbidden_test_ood": not final_mode,
        "final_test_ood_used_once": final_mode,
        "role_counts": {role: len(role_rows) for role, role_rows in roles.items()},
    }
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True).encode()
    ).hexdigest()[:10]
    prefix = {
        "weighted": "eef",
        "classconditional": "classconditional",
        "globalconditional": "globalconditional",
        "minimum": "and_min",
        "logistic": "aux_logistic",
        "operatingconditional": "operatingconditional",
        "pooledoperating": "pooledoperating",
        "aligned": "aligned",
        "alignedoperating": "alignedoperating",
        "hierarchicalaligned": "hierarchicalaligned",
        "alignedmargin": "alignedmargin",
    }[args.fusion_rule]
    output = args.output_root / f"{prefix}_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    write_evidence(
        output / f"{prefix}_evidence.csv",
        arrays,
        classes,
        teacher_predictions,
        ovr_logits,
        raw_entropy,
        entropy_q,
        ovr_q,
        fused,
        metrics[primary_name]["threshold"],
        args.fusion_rule,
        fusion_parameters,
        diagnostic_scores,
    )
    payload = {
        "config": resolved,
        "spearman_entropy_ovr": correlations,
        "methods": metrics,
        "primary_method": primary_name,
        "gates": {
            "endpoints": endpoint_gate,
            "historical_no_oe_dual": reference_gate,
            "original_oe_eef": oe_reference_gate,
            "interpretability": interpretation_gate,
            "fusion_parameters": fusion_parameters,
            "overall_passed": bool(overall_passed),
        },
        "warning": (
            f"{fold} OOD is consumed development data. Exactly one preregistered "
            "fusion rule was evaluated; do not tune on this result or Test_OOD."
        ),
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for name, metric in metrics.items():
        print(
            f"{name:26s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} "
            f"K+1F1={metric['macro_f1_k1']:.4f}"
        )
    print("Spearman(Entropy, OvR):", json.dumps(correlations))
    print("Gates:", json.dumps(payload["gates"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
