"""Selected research implementations, source-identical bodies; see release/source_provenance.json."""
from __future__ import annotations
import numpy as np
import torch

class LayerCapture:
    """Observe blocks without replacing their forward or touching LoRA."""
    def __init__(self, model):
        self.model = model
        self.values = []
        self.handles = [b.register_forward_hook(self._hook) for b in model.blocks]

    def _hook(self, module, args, output):
        if output.ndim != 3:
            raise RuntimeError('Expected batch/token/channel block output')
        self.values.append(self.model.norm(output[:, 0, :]).detach())

    @torch.inference_mode()
    def __call__(self, images):
        self.values = []
        final = self.model(images)
        if len(self.values) != len(self.handles):
            raise RuntimeError('A block hook was skipped')
        h = torch.stack(self.values, dim=1)
        if not torch.allclose(h[:, -1], final, atol=2e-5, rtol=2e-5):
            raise RuntimeError('Captured last CLS differs from original forward')
        norms = h.norm(dim=2, keepdim=True)
        if not torch.isfinite(h).all() or (norms <= 1e-8).any():
            raise RuntimeError('Invalid/zero layer feature')
        return final, h / norms, norms[:, -1, 0]

    def close(self):
        for h in self.handles:
            h.remove()
        self.values = []

def mix(unit, weights, norm=None, chunk=512):
    weights = np.asarray(weights, dtype=np.float64)
    if (unit.ndim != 3 or not len(unit) or weights.shape != (unit.shape[1],)
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isclose(weights.sum(), 1., atol=1e-10)):
        raise ValueError('Invalid convex layer weights')
    if norm is not None and (np.shape(norm) != (len(unit),)
            or not np.isfinite(norm).all() or np.any(norm <= 0)):
        raise ValueError('Invalid last-layer norms')
    result = np.empty((len(unit), unit.shape[2]), dtype=np.float32)
    for start in range(0, len(unit), chunk):
        x = unit[start:start+chunk]
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite layer features')
        h = np.einsum('nld,l->nd', x.astype(np.float64), weights)
        if norm is not None:
            h *= norm[start:start+chunk, None]
        result[start:start+chunk] = h
    return result

def contributions(unit, norm, alpha, weight, bias, expert):
    """Exact fixed-expert logit decomposition, not causal/physical attribution."""
    w = np.asarray(weight, dtype=np.float64)[expert]
    terms = np.einsum('nld,nd->nl', np.asarray(unit, dtype=np.float64), w)
    terms *= np.asarray(norm)[:, None] * np.asarray(alpha)[None, :]
    return terms, terms.sum(axis=1) + np.asarray(bias)[expert]
