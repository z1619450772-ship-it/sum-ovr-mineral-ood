from mineral_ftof.fusion import material_improvement_gate


def test_material_improvement_gate_requires_far_gain_and_preservation():
    reference = {
        "macro_far": 0.75,
        "macro_auroc_id_positive": 0.78,
        "standard_fpr95": 0.67,
        "macro_f1_k1": 0.46,
    }
    candidate = {
        "macro_far": 0.74,
        "macro_auroc_id_positive": 0.79,
        "standard_fpr95": 0.66,
        "macro_f1_k1": 0.456,
    }
    assert material_improvement_gate(candidate, reference)["passed"]
    candidate["macro_far"] = 0.741
    assert not material_improvement_gate(candidate, reference)["passed"]
