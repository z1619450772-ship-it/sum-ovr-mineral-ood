"""Independent implementations of cited objectives on fixed DINO features.

Not an end-to-end reproduction. Energy: Liu et al. NeurIPS 2020 squared hinges;
BinDisc: Bitterwolf et al. ICML 2022; ImOOD: Liu et al. NeurIPS 2024 Eqs.7-8,
cross-checked against D2I-ai/imood/models/base.py. See SPEC.md for adaptations.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BaselineHead(nn.Module):
    def __init__(self, initial, family, hidden_binary=False):
        super().__init__()
        self.linear = nn.Linear(initial['linear.weight'].shape[1], initial['linear.weight'].shape[0])
        self.linear.load_state_dict({k.removeprefix('linear.'): v for k, v in initial.items()})
        self.family = family
        if family in ('binary', 'imood'):
            if hidden_binary:
                self.detector = nn.Sequential(nn.Linear(self.linear.in_features, self.linear.out_features),
                                              nn.ReLU(), nn.Linear(self.linear.out_features, 1))
                self.detector[0].load_state_dict(self.linear.state_dict())
                nn.init.zeros_(self.detector[2].weight); nn.init.zeros_(self.detector[2].bias)
            else:
                self.detector = nn.Linear(self.linear.in_features, 1)
                nn.init.zeros_(self.detector.weight); nn.init.zeros_(self.detector.bias)
        if family == 'imood':
            self.gamma = nn.Linear(self.linear.in_features, self.linear.out_features)
            # Explicit adaptation: gamma=1 initially; no extra random-map advantage.
            nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)

    def forward(self, x):
        return self.linear(x)


def class_prior(labels, classes=36):
    counts = np.bincount(np.asarray(labels), minlength=classes).astype(np.float64)
    if len(counts) != classes or np.any(counts <= 0):
        raise ValueError('Every ID class must occur in Train-ID')
    return (counts / counts.sum()).astype(np.float32)


def energy_margin_fit(initial_logits, gap):
    """Margins from initialization Train-ID only, before any dev/OOD scoring.

    m_in=median E - half gap; m_out=median E + half gap. The gap uses
    q90(E)-q10(E), floored at 1, to avoid transferring CIFAR-specific logit units.
    This scaling rule is our declared adaptation; the hinge objective is original.
    """
    z = torch.as_tensor(initial_logits, dtype=torch.float64)
    if z.ndim != 2 or not len(z) or not torch.isfinite(z).all() or gap <= 0:
        raise ValueError('Invalid training-only energy margin inputs')
    e = -torch.logsumexp(z, dim=1).numpy()
    q10, med, q90 = np.quantile(e, (.1, .5, .9), method='linear')
    scale = max(float(q90 - q10), 1.)
    return dict(m_in=float(med - .5 * gap * scale), m_out=float(med + .5 * gap * scale),
                gap_scale=float(gap), train_energy_q10=float(q10), train_energy_median=float(med),
                train_energy_q90=float(q90), scale=scale, fit_role='Train-ID initialization only')


def energy_penalty(z_id, z_aux, margins):
    if not margins['m_in'] < margins['m_out']:
        raise ValueError('Energy margins must be ordered')
    ei, eo = -torch.logsumexp(z_id, 1), -torch.logsumexp(z_aux, 1)
    return F.relu(ei - margins['m_in']).square().mean() + F.relu(margins['m_out'] - eo).square().mean()


def prior_adjustment(logits, prior):
    """log(mean_k posterior_k / prior_k), official ImOOD inference sign."""
    p = torch.as_tensor(prior, dtype=logits.dtype, device=logits.device)
    if p.ndim != 1 or p.shape[0] != logits.shape[1] or not bool(torch.all(p > 0)):
        raise ValueError('Invalid fixed Train-ID prior')
    return torch.logsumexp(F.log_softmax(logits, dim=1) - p.log()[None, :], dim=1) - np.log(len(p))


def calibrated_delta(log_beta, detached_logits, n_id):
    """Official clip(beta+(beta-1)*exp(g), .1, 10), in a stable form.

    All inputs are detached here, including beta, as in the author implementation.
    Positive log-beta is evaluated in log space; negative beta-1 in float64.
    """
    b, g = log_beta.detach().double(), detached_logits.detach().double()
    log_delta = torch.empty_like(b)
    positive = b >= 0
    bp = b[positive]
    log_beta_minus_one = bp + torch.log(-torch.expm1(-bp))
    log_delta[positive] = torch.logaddexp(bp, log_beta_minus_one + g[positive])
    bn = b[~positive].exp()
    negative_delta = bn - (1 - bn) * g[~positive].clamp(max=80).exp()
    log_delta[~positive] = negative_delta.clamp(.1, 10).log()
    log_delta = log_delta.clamp(np.log(.1), np.log(10.))
    # ID delta>=1; OOD delta<=1. Detachment is essential for faithful gradients.
    log_delta[:n_id] = log_delta[:n_id].clamp(min=0)
    log_delta[n_id:] = log_delta[n_id:].clamp(max=0)
    return log_delta.to(detached_logits.dtype)


def imood_parts(g, log_gamma, z_aux, labels, prior):
    n_id, classes = len(labels), len(prior)
    if (g.ndim != 1 or log_gamma.shape != (len(g), classes)
            or len(z_aux) + n_id != len(g)):
        raise ValueError('ImOOD batch roles do not align')
    posterior_id = .8 * F.one_hot(labels, classes).to(g.dtype) + .2 / classes
    log_post = torch.cat((posterior_id.log(), F.log_softmax(z_aux.detach(), dim=1)))
    log_lambda = log_gamma.clamp(min=np.log(1e-4))
    log_beta = torch.logsumexp(log_lambda + log_post - prior.log()[None, :], 1) - np.log(classes)
    gamma_loss = F.relu(log_beta + F.logsigmoid(g.detach())).mean()
    delta = calibrated_delta(log_beta, g, n_id)
    target = torch.cat((torch.ones_like(g[:n_id]), torch.zeros_like(g[n_id:])))
    bce = F.binary_cross_entropy_with_logits(g - delta, target)
    return bce, gamma_loss, dict(delta_mean=delta.mean().detach(),
                                 log_beta_mean=log_beta.mean().detach())


def loss_parts(model, xi, yi, xa, class_weights, prior, arm, margins):
    zi, za = model(xi), model(xa)
    if arm.logit_adjust:
        # Original ImOOD-style logit-adjusted CE, not double-reweighted CE.
        classification = F.cross_entropy(zi + prior.log()[None, :], yi)
    else:
        classification = F.cross_entropy(zi, yi, weight=class_weights)
    gamma = classification.new_zeros(())
    if arm.family == 'energy':
        detection = energy_penalty(zi, za, margins)
    else:
        gi, ga = model.detector(xi).squeeze(1), model.detector(xa).squeeze(1)
        if arm.family == 'imood':
            bce, gamma, _ = imood_parts(torch.cat((gi, ga)), model.gamma(torch.cat((xi, xa))), za, yi, prior)
            detection = bce + gamma
        else:
            wi = prior[yi].reciprocal() if arm.balanced_binary else torch.ones_like(gi)
            # Each role has half mass, even for the final partial ID batch.
            id_loss = (F.softplus(-gi) * wi).sum() / wi.sum()
            detection = .5 * (id_loss + F.softplus(ga).mean())
    total = classification + arm.coefficient * detection
    return total, dict(classification=classification, detection=detection, gamma=gamma)


@torch.no_grad()
def head_scores(model, features, prior, arm, device, batch_size=1024):
    values = {s: [] for s in arm.scores}
    native = []
    for start in range(0, len(features), batch_size):
        x = torch.as_tensor(features[start:start+batch_size], dtype=torch.float32, device=device)
        z = model(x)
        adjust = prior_adjustment(z, prior)
        if arm.family == 'energy':
            known = torch.logsumexp(z, 1)
            scores = dict(energy=known, energy_prior_norm=known + adjust)
        else:
            # Logit is monotone in sigmoid and avoids avoidable saturation/ties.
            g = model.detector(x).squeeze(1)
            scores = dict(binary=g, binary_prior_norm=g + adjust)
        for key in values:
            s = scores[key].cpu().numpy().astype(np.float64)
            if not np.isfinite(s).all():
                raise RuntimeError('Nonfinite detector score')
            values[key].append(s)
        native.append(z.argmax(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in values.items()}, np.concatenate(native)


def fit_principal_space(x, max_dim):
    x = np.asarray(x)
    if (x.ndim != 2 or len(x) <= max_dim or max_dim >= x.shape[1]
            or not np.isfinite(x).all()):
        raise ValueError('Invalid Train-ID principal-space fit')
    mean = x.mean(0, dtype=np.float64)
    cov = np.zeros((x.shape[1], x.shape[1]), np.float64)
    for start in range(0, len(x), 2048):
        centered = x[start:start+2048].astype(np.float64) - mean
        cov += centered.T @ centered
    eigenvalues, vectors = np.linalg.eigh(cov / (len(x) - 1))
    return dict(mean=mean, components=vectors[:, ::-1][:, :max_dim].copy(),
                eigenvalues=eigenvalues[::-1].copy())


def neco_scores(x, logits, fit, dimension):
    if not 0 < dimension <= fit['components'].shape[1]:
        raise ValueError('Invalid principal dimension')
    x, z = np.asarray(x, np.float64), np.asarray(logits, np.float64)
    norm = np.linalg.norm(x, axis=1)
    if np.any(norm <= 1e-12):
        raise ValueError('Zero feature norm')
    # Eq.(6): project h itself, not (h-mean). The covariance fit is centered.
    ratio = np.linalg.norm(x @ fit['components'][:, :dimension], axis=1) / norm
    return ratio * z.max(1)  # ViT MaxLogit calibration described in Sec.4.1.


def fdbd_scores(x, weight, bias, center):
    x, w, b, mu = [np.asarray(v, np.float64) for v in (x, weight, bias, center)]
    denominator = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=2)
    if np.any(denominator[~np.eye(len(w), dtype=bool)] <= 1e-12):
        raise ValueError('Coincident classifier weight vectors')
    np.fill_diagonal(denominator, 1.)
    radius = np.linalg.norm(x - mu, axis=1)
    if np.any(radius <= 1e-12):
        raise ValueError('Feature at fitted center')
    z = x @ w.T + b
    prediction = z.argmax(1)
    return ((z.max(1)[:, None] - z) / denominator[prediction]).sum(1) / radius
