import numpy as np
import torch

from mineral_ftof.models import LinearHead, logits
from mineral_ftof.ovr import (
    binary_score,
    ovr_aux_loss,
    ovr_id_loss,
    ovr_score,
    teacher_aligned_ovr_score,
    train_binary_head,
    train_ovr_head,
)


def toy_data():
    rng = np.random.default_rng(17)
    id_features = rng.normal(size=(36, 8)).astype(np.float32)
    id_labels = np.repeat(np.arange(3), 12)
    aux_features = rng.normal(size=(24, 8)).astype(np.float32)
    aux_groups = np.repeat(np.arange(4), 6)
    teacher = LinearHead(8, 3)
    return teacher, id_features, id_labels, aux_features, aux_groups


def test_ovr_losses_reward_correct_evidence():
    labels = torch.tensor([0, 1])
    weights = torch.ones(2)
    good = torch.tensor([[4.0, -3.0, -2.0], [-2.0, 4.0, -3.0]])
    bad = -good
    assert ovr_id_loss(good, labels, weights) < ovr_id_loss(bad, labels, weights)
    assert ovr_aux_loss(torch.full((3, 4), -4.0), "hard") < ovr_aux_loss(
        torch.full((3, 4), 4.0), "hard"
    )


def test_ovr_training_and_scores_are_finite():
    teacher, x_id, y_id, x_aux, groups = toy_data()
    for mode in ("none", "mean", "hard"):
        model, history = train_ovr_head(
            teacher, x_id, y_id, x_aux, groups, 3, "cpu",
            aux_mode=mode, epochs=1, batch_size=9, seed=3,
        )
        values = logits(model, x_id, "cpu")
        scores = ovr_score(values)
        assert len(history) == 1
        assert np.isfinite(history[0]["loss"])
        assert scores.shape == (len(x_id),)
        assert np.all((scores >= 0) & (scores <= 1))


def test_teacher_aligned_ovr_score_reads_teacher_expert():
    values = np.asarray([[4.0, -2.0], [-1.0, 3.0]])
    scores = teacher_aligned_ovr_score(values, np.asarray([1, 0]))
    expected = torch.sigmoid(torch.tensor([-2.0, -1.0])).numpy()
    np.testing.assert_allclose(scores, expected)


def test_teacher_aligned_ovr_score_rejects_invalid_prediction():
    try:
        teacher_aligned_ovr_score(np.zeros((1, 2)), np.asarray([2]))
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range teacher prediction must fail")


def test_binary_control_training_and_scores_are_finite():
    _, x_id, y_id, x_aux, groups = toy_data()
    model, history = train_binary_head(
        x_id, y_id, x_aux, groups, 3, "cpu", epochs=1, batch_size=9, seed=5
    )
    scores = binary_score(logits(model, x_aux, "cpu"))
    assert len(history) == 1
    assert scores.shape == (len(x_aux),)
    assert np.all(np.isfinite(scores))
