import torch
from torch import nn

from mineral_ftof.lora import (
    LoRAQKV,
    inject_dinov2_qv_lora,
    load_trainable_state_dict,
    lora_parameters,
    trainable_state_dict,
)


class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = Attention(dim)


class ToyBackbone(nn.Module):
    def __init__(self, dim=8, blocks=6):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim) for _ in range(blocks)])


def test_zero_initialized_lora_preserves_qkv_output():
    base = nn.Linear(8, 24)
    x = torch.randn(2, 5, 8)
    expected = base(x)
    adapted = LoRAQKV(base, rank=2, alpha=4)
    assert torch.allclose(adapted(x), expected)
    assert all(not parameter.requires_grad for parameter in adapted.base.parameters())


def test_last_block_injection_and_trainable_roundtrip():
    model = ToyBackbone().to(dtype=torch.float64)
    selected = inject_dinov2_qv_lora(model, last_blocks=2, rank=2)
    assert selected == [4, 5]
    assert isinstance(model.blocks[4].attn.qkv, LoRAQKV)
    assert model.blocks[4].attn.qkv.q_a.weight.dtype == torch.float64
    assert not isinstance(model.blocks[3].attn.qkv, LoRAQKV)
    assert len(lora_parameters(model)) == 8
    assert all(parameter.requires_grad for parameter in lora_parameters(model))

    state = trainable_state_dict(model)
    with torch.no_grad():
        next(iter(lora_parameters(model))).add_(1.0)
    load_trainable_state_dict(model, state)
    assert set(state) == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def test_injection_preserves_eval_mode_for_new_dropout_modules():
    model = ToyBackbone().eval()
    inject_dinov2_qv_lora(model, last_blocks=2, rank=2, dropout=0.5)
    for index in (4, 5):
        adapted = model.blocks[index].attn.qkv
        assert not adapted.training
