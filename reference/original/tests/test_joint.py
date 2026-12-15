import torch

from mineral_ftof.joint import joint_alignment_loss


def test_joint_alignment_loss_is_finite_and_backpropagates_all_logits():
    tensors = [torch.randn(4, 3, requires_grad=True) for _ in range(4)]
    labels = torch.tensor([0, 1, 2, 1])
    total, parts = joint_alignment_loss(
        *tensors,
        labels,
        torch.ones(3),
        ovr_id_weight=0.5,
        oe_weight=0.05,
        ovr_aux_weight=0.2,
    )
    assert torch.isfinite(total)
    assert set(parts) == {
        "teacher_id_loss",
        "ovr_id_loss",
        "oe_loss",
        "ovr_aux_loss",
        "aux_entropy",
        "aux_max_probability",
    }
    total.backward()
    assert all(tensor.grad is not None for tensor in tensors)


def test_joint_alignment_loss_rejects_unbounded_weights():
    logits = torch.randn(2, 3)
    try:
        joint_alignment_loss(
            logits,
            logits,
            logits,
            logits,
            torch.tensor([0, 1]),
            torch.ones(3),
            ovr_id_weight=1.1,
            oe_weight=0.05,
            ovr_aux_weight=0.2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("unbounded loss weights must fail closed")
