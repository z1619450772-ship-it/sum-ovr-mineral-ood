"""Compact read-only image inference and checksummed resumable shards."""
import hashlib
import io
import time
import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from context import DATA, LayerCapture, mix, load_backbone, layer_mapping, mean_abs
from common import save_npz, load_npz, freeze_json, digest, sha, read_json
from policy import ROLES


class CheckedImages(Dataset):
    def __init__(self, ctx, role, rows, transform):
        actual=role if ctx.mode=='full' else ('train_aux' if role=='ood_test' else 'calibration_id')
        prefix={'threshold_id':'ID','test_id':'ID','ood_test':'Test_OOD','calibration_id':'ID','train_aux':'Train_OOD'}[actual]
        from pathlib import Path
        self.items=[];self.transform=transform
        for row in rows:
            p=row['relative_path'];rel=Path(p)
            if row['role']!=actual or len(rel.parts)!=3 or rel.parts[:2]!=(prefix,row['label']) or '..' in rel.parts:
                raise RuntimeError('Image outside role allowlist: '+p)
            key='/'.join(rel.parts[:2]);base=Path(ctx.pinned[key]);path=(DATA/rel).resolve(strict=True)
            if (DATA/key).resolve()!=base or not path.is_relative_to(base):raise RuntimeError('Image escapes pinned directory: '+p)
            self.items.append((path,p,row['bytes'],ctx.hashes[p],p in ctx.bad_paths))

    def __len__(self):return len(self.items)

    def __getitem__(self,idx):
        path,p,n,h,allow=self.items[idx];raw=path.read_bytes()
        if len(raw)!=n or hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError('Audit byte identity changed: '+p)
        previous=ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES=allow
            with Image.open(io.BytesIO(raw)) as im:return self.transform(im.convert('RGB')),p
        finally:ImageFile.LOAD_TRUNCATED_IMAGES=previous


class Extractor:
    def __init__(self,ctx,seed):
        self.capture=None;self.handle=None
        if seed==2026:
            self.model=resnet50(weights=None,num_classes=36)
            self.model.load_state_dict(ctx.domain.ck['model'],strict=True)
            self.model.eval().requires_grad_(False).to('cuda')
            self.transform=ResNet50_Weights.IMAGENET1K_V2.transforms()
            self.current=None
            self.handle=layer_mapping(self.model).register_forward_hook(self.hook)
            self.batch=128
        else:
            self.model,self.transform=load_backbone(ctx.inputs.by_seed[seed],'cuda')
            self.capture=LayerCapture(self.model);self.batch=64

    def hook(self,module,args,output):self.current=mean_abs(output)

    @torch.inference_mode()
    def forward(self,images):
        images=images.to('cuda',non_blocking=True)
        if self.capture is not None:
            last,unit,norm=self.capture(images)
            return dict(last=last.cpu().numpy(),equal=mix(unit.cpu().numpy(),np.ones(12)/12,norm.cpu().numpy()))
        self.current=None;z=self.model(images)
        if self.current is None:raise RuntimeError('ResNet hook did not run')
        return dict(shallow=self.current.cpu().numpy(),logits=z.cpu().numpy())

    def close(self):
        if self.capture:self.capture.close()
        if self.handle:self.handle.remove()
        del self.model,self.capture


def extract(ctx,out,token,seed,role,progress,authorized=False):
    if role not in ROLES or (role!='threshold_id' and not authorized):
        raise RuntimeError('Evaluation images cannot open before the threshold lock')
    rows=ctx.rows[role];folder=out/f'seed{seed}'/'features'/role;folder.mkdir(parents=True,exist_ok=True)
    began=time.monotonic();parts=[];model=None;processed=0
    try:
        for start in range(0,len(rows),512):
            rr=rows[start:start+512];paths=[r['relative_path'] for r in rr]
            p=folder/f'{start:07d}.npz';marker=p.with_suffix('.json')
            identity=dict(protocol=token,seed=seed,role=role,start=start,rows=digest(rr))
            if marker.exists():
                desc=read_json(marker)
                if desc['identity']!=identity:raise RuntimeError('Wrong cached feature identity')
                q=load_npz(p,desc['sha256'])
            else:
                if model is None:model=Extractor(ctx,seed)
                dataset=CheckedImages(ctx,role,rr,model.transform)
                loader=DataLoader(dataset,batch_size=model.batch,shuffle=False,num_workers=4,pin_memory=True)
                fragments=[];actual=[]
                for images,pp in loader:
                    fragments.append(model.forward(images));actual.extend(pp)
                if paths!=actual:raise RuntimeError('Feature extraction order changed')
                q={k:np.concatenate([f[k] for f in fragments]) for k in fragments[0]};q['paths']=np.array(paths)
                save_npz(p,q);freeze_json(marker,dict(identity=identity,sha256=sha(p)));processed+=len(rr)
            dims={'shallow':64,'logits':36} if seed==2026 else {'last':768,'equal':768}
            if (set(q)!=set(dims)|{'paths'} or q['paths'].tolist()!=paths or any(
                q[k].shape!=(len(rr),dim) or q[k].dtype!=np.float32 or not np.isfinite(q[k]).all() for k,dim in dims.items())):
                raise RuntimeError('Invalid feature shard: '+str(p))
            parts.append(q);done=start+len(rr);speed=processed/max(time.monotonic()-began,1e-6)
            progress.update('feature_shard',teacher_seed=seed,role=role,images_done=done,images_total=len(rows),
                percent=round(100*done/len(rows),2),stage_eta_seconds=round((len(rows)-done)/speed,1) if speed else None)
    finally:
        if model is not None:model.close()
    return {k:np.concatenate([f[k] for f in parts]) for k in parts[0]}
