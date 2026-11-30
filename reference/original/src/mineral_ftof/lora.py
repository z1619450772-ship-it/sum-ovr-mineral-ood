from __future__ import annotations

import math

import torch
from torch import nn


class LoRAQKV(nn.Module):
    """Add low-rank updates to the Q and V slices of a fused QKV linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0,
                 dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("base must be torch.nn.Linear")
        if base.out_features != 3 * base.in_features:
            raise ValueError("LoRAQKV requires a fused [Q,K,V] projection")
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / rank
        dim = base.in_features
        self.dropout = nn.Dropout(dropout)
        self.q_a = nn.Linear(dim, rank, bias=False)
        self.q_b = nn.Linear(rank, dim, bias=False)
        self.v_a = nn.Linear(dim, rank, bias=False)
        self.v_b = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.q_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        adapted = self.dropout(x)
        q = q + self.scale * self.q_b(self.q_a(adapted))
        v = v + self.scale * self.v_b(self.v_a(adapted))
        return torch.cat([q, k, v], dim=-1)


def inject_dinov2_qv_lora(backbone, *, last_blocks: int = 4, rank: int = 16,
                           alpha: float = 16.0, dropout: float = 0.0):
    """Freeze a timm DINOv2 ViT and inject Q/V LoRA into its last blocks."""
    blocks = getattr(backbone, "blocks", None)
    if blocks is None or not 0 < last_blocks <= len(blocks):
        raise ValueError("Invalid DINOv2 block selection")
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    selected = list(range(len(blocks) - last_blocks, len(blocks)))
    for index in selected:
        qkv = blocks[index].attn.qkv
        if isinstance(qkv, LoRAQKV):
            raise ValueError(f"Block {index} already contains LoRA")
        adapted = LoRAQKV(qkv, rank, alpha, dropout).to(
            device=qkv.weight.device,
            dtype=qkv.weight.dtype,
        )
        adapted.train(qkv.training)
        blocks[index].attn.qkv = adapted
    return selected


def lora_parameters(module):
    return [
        parameter for name, parameter in module.named_parameters()
        if parameter.requires_grad and any(token in name for token in ("q_a", "q_b", "v_a", "v_b"))
    ]


def trainable_state_dict(module) -> dict[str, torch.Tensor]:
    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items() if name in trainable
    }


def load_trainable_state_dict(module, state: dict[str, torch.Tensor]):
    parameters = dict(module.named_parameters())
    expected = {name for name, parameter in parameters.items() if parameter.requires_grad}
    if set(state) != expected:
        missing = sorted(expected - set(state))
        extra = sorted(set(state) - expected)
        raise ValueError({"missing": missing, "extra": extra})
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))
