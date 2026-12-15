"""AOE-inspired feature-space energy FGSM, not a full image-level AOE port.

Botschen et al., CVPRW 2025 SAIAD; author energy_attack uses x-eps*sign(grad E).
Here E(h)=-logsumexp(Wh+b), so -grad_h E=softmax(Wh+b)@W exactly.
Only training auxiliary features are perturbed. All gradients through the
augmentation generator are stopped; no higher-order/adversarial weight update.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F

ARMS=('uniform_continue','uniform_random','uniform_aoe')
PRIMARY='uniform_aoe'
FEATURE_RELATIVE_RADIUS=.02
EPOCHS=5


def feature_epsilon(train_id_features):
    x=np.asarray(train_id_features)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('A finite training ID feature matrix is required')
    norms=np.linalg.norm(x.astype(np.float64),axis=1)
    median=float(np.median(norms))
    if median<=0: raise ValueError('Degenerate training ID feature scale')
    return dict(epsilon_linf=FEATURE_RELATIVE_RADIUS*median/math.sqrt(x.shape[1]),
                median_id_l2=median,nominal_delta_l2=FEATURE_RELATIVE_RADIUS*median,
                relative_radius=FEATURE_RELATIVE_RADIUS,dimension=x.shape[1],
                fit_source='Train-ID features only; fixed 2% design choice, no dev metric tuning')


@torch.no_grad()
def energy_direction(features,weight,bias):
    if (features.ndim!=2 or weight.ndim!=2 or not len(features)
            or features.shape[1]!=weight.shape[1] or bias.shape!=(len(weight),)
            or not all(torch.isfinite(v).all() for v in (features,weight,bias))):
        raise ValueError('Invalid affine feature/head inputs')
    z=F.linear(features,weight,bias)
    return z.softmax(1)@weight


@torch.no_grad()
def perturb(features,weight,bias,arm,epsilon,generator=None):
    if arm not in ARMS or not math.isfinite(epsilon) or epsilon<0:
        raise ValueError('Invalid perturbation arm or epsilon')
    if features.ndim!=2 or not len(features) or not torch.isfinite(features).all():
        raise ValueError('Invalid auxiliary features')
    h=features.detach()
    if arm=='uniform_continue' or epsilon==0:
        return h.clone(),torch.zeros_like(h)
    if arm=='uniform_aoe':
        delta=epsilon*energy_direction(h,weight.detach(),bias.detach()).sign()
    else:
        if generator is None: raise ValueError('Random arm requires a dedicated generator')
        # Independent Rademacher signs: same L-infinity and nominal L2 size as FGSM.
        signs=torch.randint(0,2,h.shape,device=h.device,generator=generator)*2-1
        delta=epsilon*signs.to(h.dtype)
    return h+delta,delta


def uniform_auxiliary_loss(logits):
    if logits.ndim!=2 or logits.shape[1]<2:
        raise ValueError('Expected NxK logits')
    absolute=F.softplus(logits).sum(1).mean()
    relative=(torch.logsumexp(logits,1)-logits.mean(1)).mean()
    return .2*absolute+.5*relative


def exposure_loss(clean_logits,modified_logits):
    # Fixed total OE strength, not twice the auxiliary-loss coefficient.
    return .5*uniform_auxiliary_loss(clean_logits)+.5*uniform_auxiliary_loss(modified_logits)


def epoch_streams(labels,aux_names,epoch,seed,batch_size):
    if epoch<0 or batch_size<1: raise ValueError('Invalid epoch/batch size')
    n=len(labels)
    if not n or not len(aux_names): raise ValueError('Empty training pools')
    steps=math.ceil(n/batch_size)
    _,inv,counts=np.unique(aux_names,return_inverse=True,return_counts=True)
    probabilities=1./(len(counts)*counts[inv])
    # Namespaced independent streams, identical across all three arms.
    order=np.random.default_rng(seed+800003+100003*epoch).permutation(n)
    aux=np.random.default_rng(seed+800004+100003*epoch).choice(len(aux_names),
            size=steps*batch_size,replace=True,p=probabilities)
    return order,aux


def module_gate(clean,random,original_uniform,original_sum,candidate,*,smoke=False):
    # Same prospective guard implementation as the last module screen.
    from patt_fc import promotion_gate,guard_against
    practical=promotion_gate(clean,original_uniform,original_sum,candidate)
    specificity=guard_against(random,candidate,.01)
    return dict(passed=bool(practical['passed'] and specificity['passed'] and not smoke),
                versus_clean_and_original=practical,versus_random=specificity,
                eligible_evidence_level=not smoke)
