import numpy as np
import torch

from mineral_ftof.rna import RNAAdapter, representation_norm_score, train_rna_adapter


def test_rna_adapter_shapes_and_nonnegative_id_score():
    model = RNAAdapter(8, 3, feature_dim=6, projection_dim=4)
    logits, scores = representation_norm_score(
        model, np.ones((5, 8), dtype=np.float32), "cpu", batch_size=2
    )
    assert logits.shape == (5, 3)
    assert scores.shape == (5,)
    assert np.all(scores >= 0)


def test_rna_training_runs_with_and_without_aux_bn():
    rng = np.random.default_rng(7)
    id_features = rng.normal(size=(24, 8)).astype(np.float32)
    id_labels = np.repeat(np.arange(3), 8)
    aux_features = rng.normal(size=(18, 8)).astype(np.float32)
    aux_groups = np.repeat(np.arange(3), 6)
    for use_aux in (False, True):
        model, history = train_rna_adapter(
            id_features,
            id_labels,
            aux_features,
            aux_groups,
            np.asarray([8, 8, 8]),
            3,
            "cpu",
            epochs=1,
            batch_size=6,
            use_aux_bn=use_aux,
            seed=11,
        )
        assert len(history) == 1
        assert np.isfinite(history[0]["loss"])
        _, scores = representation_norm_score(model, id_features, "cpu")
        assert np.all(np.isfinite(scores))


def test_rna_requires_valid_full_class_prior():
    rng = np.random.default_rng(9)
    features = rng.normal(size=(12, 5)).astype(np.float32)
    labels = np.repeat(np.arange(3), 4)
    try:
        train_rna_adapter(
            features, labels, features, labels, np.asarray([4, 4]), 3, "cpu",
            epochs=1, batch_size=4,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("invalid class_counts must be rejected")

