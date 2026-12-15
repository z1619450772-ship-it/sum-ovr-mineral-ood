from mineral_ftof.fusion import (
    entropy_expert_gate,
    four_metric_reference_gate,
)


def test_entropy_expert_gate_requires_both_endpoints():
    entropy = {
        "macro_far": 0.76,
        "macro_auroc_id_positive": 0.77,
        "standard_fpr95": 0.67,
        "macro_f1_k1": 0.47,
    }
    expert = {
        "macro_far": 0.735,
        "macro_auroc_id_positive": 0.765,
        "standard_fpr95": 0.73,
        "macro_f1_k1": 0.46,
    }
    candidate = {
        "macro_far": 0.74,
        "macro_auroc_id_positive": 0.78,
        "standard_fpr95": 0.66,
        "macro_f1_k1": 0.466,
    }
    result = entropy_expert_gate(candidate, entropy, expert)
    assert result["passed"]
    assert all(result["vs_entropy"].values())
    assert all(result["vs_expert"].values())

    candidate["macro_far"] = 0.751
    assert not entropy_expert_gate(candidate, entropy, expert)["passed"]


def test_four_metric_reference_gate_requires_three_wins_and_bounded_losses():
    reference = {
        "macro_far": 0.75,
        "macro_auroc_id_positive": 0.78,
        "standard_fpr95": 0.68,
        "macro_f1_k1": 0.466,
    }
    candidate = {
        "macro_far": 0.74,
        "macro_auroc_id_positive": 0.79,
        "standard_fpr95": 0.67,
        "macro_f1_k1": 0.462,
    }
    result = four_metric_reference_gate(candidate, reference)
    assert result["passed"]
    assert result["checks"]["at_least_three_strict_wins"]

    candidate["macro_f1_k1"] = 0.460
    assert not four_metric_reference_gate(candidate, reference)["passed"]


def test_four_metric_reference_gate_rejects_only_two_wins():
    reference = {
        "macro_far": 0.75,
        "macro_auroc_id_positive": 0.78,
        "standard_fpr95": 0.68,
        "macro_f1_k1": 0.466,
    }
    candidate = {
        "macro_far": 0.74,
        "macro_auroc_id_positive": 0.79,
        "standard_fpr95": 0.681,
        "macro_f1_k1": 0.465,
    }
    assert not four_metric_reference_gate(candidate, reference)["passed"]
