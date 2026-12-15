import numpy as np

from mineral_ftof.fusion import (
    ecdf_fusion,
    empirical_id_cdf,
    energy_known_score,
    metric_gate,
)


def test_empirical_id_cdf_is_monotone_and_id_only():
    reference = np.asarray([1.0, 2.0, 3.0])
    mapped = empirical_id_cdf(reference, np.asarray([-1.0, 1.5, 9.0]))
    assert np.all(np.diff(mapped) > 0)
    assert np.all((mapped > 0.0) & (mapped < 1.0))


def test_ecdf_fusion_endpoints_and_midpoint():
    ovr = np.asarray([0.2, 0.8])
    energy = np.asarray([0.6, 0.4])
    np.testing.assert_allclose(ecdf_fusion(ovr, energy, 1.0), ovr)
    np.testing.assert_allclose(ecdf_fusion(ovr, energy, 0.0), energy)
    np.testing.assert_allclose(ecdf_fusion(ovr, energy, 0.5), [0.4, 0.6])


def test_temperature_energy_score_orientation_and_validation():
    logits = np.asarray([[4.0, 0.0], [0.0, 0.0]])
    assert energy_known_score(logits, 0.1)[0] > energy_known_score(logits, 0.1)[1]
    try:
        energy_known_score(logits, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("non-positive temperature must fail closed")


def test_metric_gate_requires_all_primary_metrics():
    energy = {
        "macro_far": 0.8,
        "macro_auroc_id_positive": 0.75,
        "standard_fpr95": 0.7,
        "macro_f1_k1": 0.45,
    }
    candidate = {
        "macro_far": 0.79,
        "macro_auroc_id_positive": 0.76,
        "standard_fpr95": 0.69,
        "macro_f1_k1": 0.446,
    }
    assert metric_gate(candidate, energy)["passed"]
    candidate["standard_fpr95"] = 0.71
    assert not metric_gate(candidate, energy)["passed"]
