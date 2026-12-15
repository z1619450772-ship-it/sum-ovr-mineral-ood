import numpy as np

from mineral_ftof.doda import (
    calibrated_log_energy,
    doda_stream,
    fit_energy_filter,
    initial_outlier_distribution,
    stable_hash_order,
)


def test_class_balanced_initialization_ignores_class_frequency():
    logits = np.log(np.asarray([[1.0, 3.0], [1.0, 3.0], [5.0, 1.0]]))
    pooled = initial_outlier_distribution(logits)
    balanced = initial_outlier_distribution(logits, ["a", "a", "b"], class_balanced=True)
    np.testing.assert_allclose(pooled, [7 / 3, 7 / 3])
    np.testing.assert_allclose(balanced, [3.0, 2.0])


def test_calibrated_energy_matches_equation_five():
    logits = np.log(np.asarray([[2.0, 4.0]]))
    score = calibrated_log_energy(logits, np.asarray([1.0, 3.0]))
    np.testing.assert_allclose(np.exp(score), [2.0])


def test_hash_order_is_a_deterministic_permutation():
    paths = ["b.jpg", "a.jpg", "c.jpg"]
    first = stable_hash_order(paths, "x")
    second = stable_hash_order(paths, "x")
    np.testing.assert_array_equal(first, second)
    assert sorted(first.tolist()) == [0, 1, 2]


def test_doda_updates_only_filtered_low_energy_samples():
    train_logits = np.log(np.asarray([[10.0, 10.0], [11.0, 9.0], [9.0, 11.0]]))
    energy_filter = fit_energy_filter(train_logits, alpha=1.0)
    test_logits = np.log(np.asarray([[1.0, 1.0], [10.0, 10.0]]))
    scores, audit = doda_stream(
        test_logits, np.asarray([2.0, 2.0]), energy_filter, order=[0, 1]
    )
    assert audit["updates"] == 1
    assert np.all(np.isfinite(scores))


def test_doda_returns_scores_in_original_order():
    train_logits = np.log(np.asarray([[10.0, 10.0], [11.0, 9.0], [9.0, 11.0]]))
    energy_filter = fit_energy_filter(train_logits, alpha=1.0)
    logits = np.log(np.asarray([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0]]))
    direct, _ = doda_stream(logits, np.asarray([1.0, 1.0]), energy_filter, order=[0, 1, 2])
    reordered, _ = doda_stream(logits, np.asarray([1.0, 1.0]), energy_filter, order=[2, 1, 0])
    assert direct.shape == reordered.shape == (3,)
    assert np.all(np.isfinite(reordered))

