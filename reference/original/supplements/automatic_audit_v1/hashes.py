"""Deterministic data-only fingerprints and exact-radius multi-index search."""
from collections import defaultdict
from pathlib import Path
import hashlib
import io
import numpy as np
from PIL import Image, ImageFile, ImageOps
from scipy.fft import dctn

ROLE_PREFIX={'train_id':'ID','calibration_id':'ID','threshold_id':'ID','test_id':'ID',
             'train_aux':'Train_OOD','ood_test':'Test_OOD'}
BLOCKS=((0,13),(13,13),(26,13),(39,13),(52,12))


def resolve_image(root,row,pinned):
    rel=Path(row['relative_path']);prefix=ROLE_PREFIX.get(row['role'])
    if (prefix is None or rel.is_absolute() or '..' in rel.parts or len(rel.parts)!=3
            or rel.parts[:2]!=(prefix,row['label'])):raise ValueError('Forbidden manifest path/role')
    key=str(Path(*rel.parts[:2]));directory=Path(pinned[key])
    if (Path(root)/key).resolve()!=directory:raise RuntimeError('Mineral directory changed')
    path=(Path(root)/rel).resolve(strict=True)
    if not path.is_relative_to(directory):raise RuntimeError('File escapes pinned mineral directory')
    return path


def image_hashes(raw):
    ImageFile.LOAD_TRUNCATED_IMAGES=False
    with Image.open(io.BytesIO(raw)) as im:im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im.load();image=ImageOps.exif_transpose(im).convert('RGB');w,h=image.size
        pixel=hashlib.sha256(f'{w}x{h}:RGB:'.encode()+image.tobytes()).hexdigest()
        gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64)
        low=dctn(gray,type=2,norm='ortho')[:8,:8].ravel();threshold=np.median(low[1:])
        bits=low>threshold;code=0
        for bit in bits:code=(code<<1)|int(bit)
        small=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS));dh=0
        for bit in (small[:,1:]>small[:,:-1]).ravel():dh=(dh<<1)|int(bit)
    return dict(width=w,height=h,rgb_pixel_sha256=pixel,phash64=f'{code:016x}',dhash64=f'{dh:016x}')


def fingerprint(args):
    row,root,pinned,expected_sha,snapshot=args
    result=dict(path=row['relative_path'],role=row['role'],label=row['label'],source_group=row['source_group'],
                manifest_bytes=int(row['bytes']),status='error',error='')
    try:
        path=resolve_image(root,row,pinned);before=path.stat()
        current=[before.st_size,before.st_mtime_ns]
        if snapshot!=current:raise RuntimeError('Image stat differs from preflight')
        raw=path.read_bytes();after=path.stat()
        if [after.st_size,after.st_mtime_ns]!=current:raise RuntimeError('Image changed during read')
        if len(raw)!=int(row['bytes']):raise RuntimeError('Manifest byte length differs')
        sha=hashlib.sha256(raw).hexdigest()
        result.update(image_sha256=sha,live_bytes=len(raw),historical_cached_sha256=expected_sha or '',
                      matches_historical_cache=(sha==expected_sha) if expected_sha else None)
        if expected_sha and sha!=expected_sha:raise RuntimeError('Image differs from historical feature bytes')
        result.update(image_hashes(raw));result['status']='ok'
    except Exception as exc:result['error']=type(exc).__name__+': '+str(exc)
    return result


def radius_pairs(codes,radius=4,max_comparisons=200_000_000,max_pairs=2_000_000):
    """Every pair at <=4 bits; no approximate sampling or bucket truncation."""
    if radius!=4:raise ValueError('Only the frozen radius4 is supported')
    groups=defaultdict(list)
    for i,value in enumerate(codes):groups[int(value)].append(i)
    buckets=[defaultdict(list) for _ in BLOCKS];unique=[];comparisons=emitted=0
    for code,indices in groups.items():
        candidate=set()
        for b,(offset,width) in enumerate(BLOCKS):candidate.update(buckets[b][(code>>offset)&((1<<width)-1)])
        for j in sorted(candidate):
            comparisons+=1
            if comparisons>max_comparisons:raise RuntimeError('Near-pair comparison limit reached; result incomplete')
            other=unique[j];dist=(code^other).bit_count()
            if dist<=radius:
                for x in groups[other]:
                    for y in indices:
                        emitted+=1
                        if emitted>max_pairs:raise RuntimeError('Near-pair output limit reached; result incomplete')
                        yield min(x,y),max(x,y),dist
        for ii,x in enumerate(indices):
            for y in indices[ii+1:]:
                emitted+=1
                if emitted>max_pairs:raise RuntimeError('Near-pair output limit reached; result incomplete')
                yield x,y,0
        j=len(unique);unique.append(code)
        for b,(offset,width) in enumerate(BLOCKS):buckets[b][(code>>offset)&((1<<width)-1)].append(j)
