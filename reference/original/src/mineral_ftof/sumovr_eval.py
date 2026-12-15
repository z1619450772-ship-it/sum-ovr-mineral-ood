"""Fixed Sum-OvR and same-representation baseline evaluation."""
import numpy as np
from .models import LinearHead, logits, msp_score, max_logit_score
from .ovr import ovr_score, teacher_aligned_ovr_score
from .fusion import energy_known_score
from .calibration import id_threshold
from .submission_eval import global_knn, fit_mahalanobis, mahalanobis_score
from .vim import fit_vim, vim_score

PRIMARY = 'sum_ovr'
HEAD_SPECS = (('none','none',0.), ('mean_020','mean',.2),
              ('hard_020','hard',.2), ('sum_ovr','mean',7.2))


def load_linear(state, device):
    k,d = state['linear.weight'].shape
    h = LinearHead(d,k).to(device)
    h.load_state_dict(state,strict=True)
    if any(not p.isfinite().all() for p in h.parameters()):
        raise ValueError('Non-finite model')
    return h.eval()


def fit_scorers(teacher_state, head_states, memory, labels, device):
    """Only Train-ID fits density/statistical baselines."""
    k,d = teacher_state['linear.weight'].shape
    teacher = load_linear(teacher_state,device)
    heads = {n:load_linear(s,device) for n,s in head_states.items()}
    means,precision,shrinkage = fit_mahalanobis(memory,labels,k)
    vm = fit_vim(memory,teacher_state['linear.weight'].cpu().numpy(),
                 teacher_state['linear.bias'].cpu().numpy(),min(512,d-1))
    return {'teacher':teacher,'heads':heads,'memory':memory,'means':means,
            'precision':precision,'vim':vm,'shrinkage':shrinkage,'device':device}


def score_features(fit, features):
    device = fit['device']
    t = logits(fit['teacher'],features,device)
    pred = t.argmax(axis=1)
    scores = {'energy':energy_known_score(t),'msp':msp_score(t),
              'maxlogit':max_logit_score(t),
              'knn50':global_knn(features,fit['memory'],k=50,device=device),
              'mahalanobis':mahalanobis_score(features,fit['means'],fit['precision']),
              'vim512':vim_score(fit['vim'],features,t)[0]}
    z = {}
    for name,head in fit['heads'].items():
        z[name] = logits(head,features,device)
        scores[name] = ovr_score(z[name])
    scores['sum_aligned'] = teacher_aligned_ovr_score(z[PRIMARY],pred)
    if any(not np.isfinite(s).all() for s in scores.values()):
        raise ValueError('Invalid score')
    return scores,pred,t,z[PRIMARY]


def fit_thresholds(scores):
    """Caller supplies Threshold-ID only; no test role accepted here."""
    return {name:id_threshold(values,.95) for name,values in scores.items()}
