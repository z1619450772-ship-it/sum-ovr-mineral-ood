"""Offline DINOv2-B/14 construction; never downloads weights implicitly."""
from pathlib import Path
import torch


def build_backbone(weights,device='cpu'):
    import timm
    from timm.data import create_transform,resolve_model_data_config
    from timm.layers import resample_abs_pos_embed
    path=Path(weights)
    if not path.is_file():raise FileNotFoundError('Provide the official local DINOv2-B/14 weights')
    model=timm.create_model('vit_base_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=224)
    state=torch.load(path,map_location='cpu',weights_only=True);state.pop('mask_token',None)
    if state['pos_embed'].shape!=model.pos_embed.shape:
        state['pos_embed']=resample_abs_pos_embed(state['pos_embed'],new_size=model.patch_embed.grid_size,
                                                 num_prefix_tokens=model.num_prefix_tokens)
    model.load_state_dict(state,strict=True)
    config=resolve_model_data_config(model);config['input_size']=(3,224,224);config['crop_pct']=1.
    transform=create_transform(**config,is_training=False)
    return model.eval().requires_grad_(False).to(device),transform
