"""ID-only paired threshold bootstrap. Descriptive; never changes thresholds."""
import numpy as np
from mineral_ftof.calibration import id_threshold


def calibration_stability(reference_fit,candidate_fit,fit_groups,reference_id,candidate_id,
                          labels,predictions,tail_labels,*,repeats=400,seed=9137):
    """No OOD argument or access; paired resampling of filename groups in fit ID.

    Evaluation ID, fitted models and class composition of evaluation ID stay fixed.
    Intervals capture empirical calibration resampling only; not model-selection,
    evaluation-sample or population uncertainty. Not a conformal coverage guarantee.
    """
    a,b,x,y=map(lambda v:np.asarray(v,dtype=float),(reference_fit,candidate_fit,reference_id,candidate_id))
    g,labels,predictions=np.asarray(fit_groups),np.asarray(labels),np.asarray(predictions)
    tails=list(tail_labels)
    if (a.ndim!=1 or b.shape!=a.shape or g.shape!=a.shape or not len(a)
        or x.ndim!=1 or y.shape!=x.shape or labels.shape!=x.shape or predictions.shape!=x.shape
        or not len(x) or repeats<100 or not tails
        or any(not np.isfinite(v).all() for v in (a,b,x,y))):
        raise ValueError('Invalid ID-only bootstrap inputs')
    _,inv=np.unique(g,return_inverse=True)
    members=[np.flatnonzero(inv==i) for i in range(int(inv.max())+1)]
    ti=[np.flatnonzero(labels==c) for c in tails]
    if any(not len(i) for i in ti): raise ValueError('Missing tail ID class')
    correct=labels==predictions
    rng=np.random.default_rng(seed)
    records=[]
    def measure(ix):
        ta,tb=id_threshold(a[ix]),id_threshold(b[ix])
        aa,bb=x>=ta,y>=tb
        return [ta,tb,aa.mean(),bb.mean(),bb.mean()-aa.mean(),
            np.mean([bb[i].mean()-aa[i].mean() for i in ti]),
            ((bb&correct).sum()-(aa&correct).sum())/len(x)]
    for _ in range(repeats):
        ix=np.concatenate([members[i] for i in rng.integers(len(members),size=len(members))])
        records.append(measure(ix))
    z=np.asarray(records)
    keys=('reference_threshold','equal_threshold','reference_id_acceptance','equal_id_acceptance',
          'id_acceptance_delta','tail_macro_acceptance_delta','id_micro_correct_accepted_delta')
    original=measure(np.arange(len(a)))
    return dict(repeats=repeats,seed=seed,fit_role='dev_threshold ID only',evaluation_role='fixed dev_id',
        statistics={k:dict(observed=float(original[i]),mean=float(z[:,i].mean()),
            descriptive_interval95=np.quantile(z[:,i],[.025,.975]).tolist()) for i,k in enumerate(keys)},
        resample_fraction_id_delta_below_minus_0_5pp=float(np.mean(z[:,4]<-.005)),
        resample_fraction_tail_delta_below_minus_0_5pp=float(np.mean(z[:,5]<-.005)),
        threshold_modified=False,ood_used=False,
        warning='Descriptive calibration-only bootstrap of filename groups; not a population risk guarantee, p-value, or threshold-selection rule.')
