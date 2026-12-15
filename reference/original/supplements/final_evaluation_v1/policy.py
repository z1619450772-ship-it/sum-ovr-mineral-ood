"""Pure, frozen model matrix and image-quality cohort policy."""
from collections import defaultdict
import hashlib
import numpy as np

ROLES=('threshold_id','test_id','ood_test')
SCENARIOS=('original','strict_fixed_threshold','strict_ID_recalibrated')
HEADS={'equal_complete_uni100':'equal','equal_idonly':'equal','equal_sum':'equal',
       'equal_uniform_only_uni100':'equal','last_sum':'last','last_complete_uni100':'last','equal_oe_uni100':'equal'}
CLASSICS=('id_msp','id_maxlogit','id_energy','id_knn50','id_mahalanobis_lw','id_vim512','equal_knn50','equal_mahalanobis_lw')
DINO_METHODS=CLASSICS+tuple(k for k in HEADS if k!='equal_oe_uni100')+('equal_oe_uni100_msp','equal_oe_uni100_energy')
DOMAIN=('resnet_msp','resnet_energy','m14_nested','m14_literal')
NATIVE=('m14_nested_native','m14_literal_native')


def quality_reasons(records,pairs):
    """Use all fixed candidates; no score, seed, or visual preference involved."""
    reasons=defaultdict(set)
    for r in records:
        if r['status']!='ok':reasons[r['path']].add('strict_decode_error')
    for r in pairs:
        for flag,reason in [('cross_role','phash_cross_role'),('cross_label','phash_cross_label')]:
            if str(r[flag])=='True':
                reasons[r['path_a']].add(reason);reasons[r['path_b']].add(reason)
    parent={r['path']:r['path'] for r in records}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for key in ('image_sha256','rgb_pixel_sha256'):
        groups=defaultdict(list)
        for r in records:
            if r.get(key):groups[r[key]].append(r)
        for group in groups.values():
            if len(group)<2:continue
            if len({(r['role'],r['label']) for r in group})!=1:raise RuntimeError('Exact cross-role/label duplicate found')
            for r in group[1:]:parent[find(r['path'])]=find(group[0]['path'])
    groups=defaultdict(list)
    for path in parent:groups[find(path)].append(path)
    for group in groups.values():
        if len(group)<2:continue
        representative=min(group,key=lambda p:hashlib.sha256(('final-quality-dedup-v1:'+p).encode()).digest())
        for p in group:
            if p!=representative:reasons[p].add('exact_duplicate_nonrepresentative')
    return {p:'|'.join(sorted(v)) for p,v in reasons.items()}


def quality_masks(rows,reasons):
    masks={r:np.array([x['relative_path'] not in reasons for x in rows[r]],dtype=bool) for r in ROLES}
    for role,rr in rows.items():
        before={x['label'] for x in rr};after={x['label'] for x,keep in zip(rr,masks[role]) if keep}
        if before!=after:raise RuntimeError('Quality filtering eliminated a class in '+role)
    return masks


def validate_index(index):
    actual=[(r['teacher_seed'],r['method']) for r in index]
    expected={(s,n) for s in (2027,3407) for n in HEADS}
    if len(actual)!=14 or len(set(actual))!=14 or set(actual)!=expected:raise RuntimeError('Wrong final model matrix')
    if any(r['route']!=HEADS[r['method']] or r['epochs']!=50 for r in index):raise RuntimeError('Wrong final route/epoch')


def validate_rows(rows):
    expected={(str(s),m,k) for s in (2027,3407) for m in DINO_METHODS for k in SCENARIOS}
    expected|={('2026',m,k) for m in DOMAIN+NATIVE for k in SCENARIOS}
    actual=[(str(r['teacher_seed']),r['method'],r['scenario']) for r in rows]
    if len(actual)!=114 or len(set(actual))!=114 or set(actual)!=expected:raise RuntimeError('Incomplete114-row final matrix')
