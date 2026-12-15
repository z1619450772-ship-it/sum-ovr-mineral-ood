import numpy as np

from mineral_ftof.metrics import evaluate_method, standard_fpr95


def test_perfect_fpr95():
    assert standard_fpr95(np.array([0.8, 0.9, 1.0]), np.array([0.0, 0.1, 0.2])) == 0.0


def test_metrics_perfect_operating_point():
    metric = evaluate_method(
        "x", [0.8, 0.9], [0.8, 0.9, 0.85, 0.95], [0.1, 0.2, 0.15, 0.25],
        ["a", "a", "b", "b"], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], 0.5,
        ["c0", "c1"], ["c1"],
    )
    assert metric["macro_far"] == 0.0
    assert metric["id_macro_k1"] == 1.0
    assert metric["macro_auroc_id_positive"] == 1.0
    assert metric["micro_auroc_id_positive"] == 1.0

