"""ID-only statistics: global kNN, shrinkage Mahalanobis and official ViM."""
import time
import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from mineral_ftof.vim import ViMModel, fit_vim, vim_score


def matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite matrix')
    return x


def unit_features(x):
    x = matrix(x).astype(np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError('Zero-norm feature is not a valid kNN input')
    return np.ascontiguousarray(x / norm, dtype=np.float32)


def knn_scores(query, memory, k=50, chunk=256, device='cpu', progress=None, **tags):
    """Negative kth squared L2 distance over the ENTIRE normalized ID bank.

    No predicted-class filtering, bank subsampling or train-query self-removal.
    Distinct fitting/evaluation sample identities are checked by the runner.
    """
    q, b = unit_features(query), unit_features(memory)
    if q.shape[1] != b.shape[1] or not 1 <= k <= len(b) or chunk < 1:
        raise ValueError('Invalid global kNN dimensions/budget')
    out = np.empty(len(q), dtype=np.float64)
    tick = time.monotonic()
    minimum = 0.
    with torch.no_grad():
        bank = torch.as_tensor(b, device=device)
        bn = (bank * bank).sum(1)[None, :]
        for start in range(0, len(q), chunk):
            x = torch.as_tensor(q[start:start + chunk], device=device)
            d2 = (x * x).sum(1)[:, None] + bn - 2 * (x @ bank.T)
            value = float(d2.min())
            minimum = min(minimum, value)
            if value < -2e-5:
                raise RuntimeError('Materially negative squared kNN distance')
            d2.clamp_min_(0)
            out[start:start + len(x)] = -torch.topk(d2, k=k, largest=False, sorted=True).values[:, -1].cpu().numpy()
            if progress is not None and (time.monotonic() - tick > 10 or start + len(x) == len(q)):
                progress.update('knn_query', query_done=start + len(x), query_total=len(q),
                                memory_rows=len(b), k=k, **tags)
                tick = time.monotonic()
        del bank
    if not np.isfinite(out).all() or np.any(out > 0):
        raise RuntimeError('Invalid global kNN ID score')
    return out, dict(k=k, memory_rows=len(b), query_rows=len(q),
                    minimum_squared_distance_before_roundoff_clamp=minimum,
                    score='negative kth squared L2 distance; high=ID',
                    normalization='per-vector float64 L2 then float32; GPU distances float32')


def fit_mahalanobis(features, labels, classes, fit_role='train_id'):
    if fit_role != 'train_id':
        raise ValueError('Mahalanobis fit cannot use calibration or OOD roles')
    x = matrix(features).astype(np.float64)
    y = np.asarray(labels)
    if (y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer)
            or classes < 2 or set(np.unique(y)) != set(range(classes))):
        raise ValueError('Invalid class labels for Mahalanobis')
    means = np.stack([x[y == c].mean(0) for c in range(classes)])
    within = x - means[y]
    estimator = LedoitWolf(assume_centered=True, store_precision=True, block_size=256).fit(within)
    covariance, precision = estimator.covariance_, estimator.precision_
    chol = np.linalg.cholesky(precision)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] <= 0 or not np.isfinite(chol).all():
        raise RuntimeError('Degenerate shrinkage Mahalanobis covariance')
    return dict(means=means, precision_cholesky=chol), dict(
        fit_role=fit_role, fit_rows=len(x), classes=classes, dim=x.shape[1],
        covariance='shared within-class LedoitWolf; assume_centered=True',
        shrinkage=float(estimator.shrinkage_), condition_number=float(eigenvalues[-1] / eigenvalues[0]),
        covariance_min_eigenvalue=float(eigenvalues[0]), score='negative minimum squared Mahalanobis distance',
        adaptation='raw last layer only; no input perturbation, no layer ensemble')


def mahalanobis_scores(features, model, chunk=512):
    x = matrix(features).astype(np.float64)
    mu, chol = model['means'], model['precision_cholesky']
    if chol.shape != (x.shape[1], x.shape[1]) or mu.shape[1] != x.shape[1] or chunk < 1:
        raise ValueError('Incompatible Mahalanobis model')
    centers = mu @ chol
    center_norms = np.square(centers).sum(1)[None, :]
    out = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), chunk):
        q = x[start:start + chunk] @ chol
        d2 = np.square(q).sum(1)[:, None] + center_norms - 2 * q @ centers.T
        scale = max(1., float(np.max(np.square(q).sum(1))))
        if np.min(d2) < -1e-9 * scale:
            raise RuntimeError('Materially negative Mahalanobis squared distance')
        out[start:start + len(q)] = -np.maximum(d2, 0).min(1)
    if not np.isfinite(out).all():
        raise RuntimeError('Nonfinite Mahalanobis score')
    return out


def fit_virtual_logit(features, state, dimension=512, fit_role='train_id'):
    if fit_role != 'train_id':
        raise ValueError('ViM may fit Train-ID only')
    x = matrix(features)
    w = state['linear.weight'].detach().cpu().numpy()
    b = state['linear.bias'].detach().cpu().numpy()
    if len(x) <= dimension:
        raise ValueError('Fit bank cannot support the fixed ViM principal dimension')
    model = fit_vim(x, w, b, principal_dimension=dimension)
    residual = np.linalg.norm((x.astype(np.float64) - model.origin) @ model.null_space, axis=1)
    if residual.mean() <= 1e-10 or not np.isfinite(model.alpha) or model.alpha <= 0:
        raise RuntimeError('ViM residual/alpha degeneracy; no silent dimension or sign change')
    packed = dict(origin=model.origin, null_space=model.null_space, alpha=np.array(model.alpha),
                  principal_dimension=np.array(dimension))
    return packed, dict(fit_role=fit_role, fit_rows=len(x), principal_dimension=dimension,
                        dim=x.shape[1], alpha=model.alpha, mean_train_residual=float(residual.mean()),
                        origin='-pinv(actual last-layer Teacher W) @ actual Teacher bias',
                        covariance='second moment about pseudo-origin, not recentered at sample mean',
                        precision='float64 eigendecomposition, fit scale and virtual score',
                        score='logsumexp(actual last-layer logits) - alpha * residual; high=ID')


def virtual_scores(features, state, packed):
    x = matrix(features).astype(np.float64)
    w = state['linear.weight'].detach().cpu().numpy().astype(np.float64)
    b = state['linear.bias'].detach().cpu().numpy().astype(np.float64)
    model = ViMModel(packed['origin'], packed['null_space'], float(packed['alpha']),
                     int(packed['principal_dimension']))
    z = x @ w.T + b
    s, energy, residual, virtual = vim_score(model, x, z)
    if not np.isfinite(s).all() or np.any(residual < 0):
        raise RuntimeError('Invalid ViM evaluation output')
    return s, dict(mean_energy=float(energy.mean()), mean_residual=float(residual.mean()),
                   mean_virtual_logit=float(virtual.mean()))
