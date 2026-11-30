# Checkpoint contents

`adapters/seed2027.pt` and `seed3407.pt` contain only the project-trained Q/V LoRA tensors, original Teacher head, final equal12 OvR detector,36 labels and original-cohort threshold. No pretrained backbone, optimizer state, training-image cache, host-specific config or credentials are included.

Use `torch.load(..., map_location='cpu', weights_only=True)`. Each artifact is derived from already frozen research checkpoints, not newly trained by repository preparation. Original teacher/detector hashes, the exported adapter hash, the exact threshold, and the required pretrained backboneSHA are listed in `weights_index.json`.

The original external file is `dinov2_vitb14_pretrain.pth`; it is not included. Obtain it from the [official DINOv2 model distribution](https://github.com/facebookresearch/dinov2#pretrained-models) under its terms and check its SHA before inference. The code does not download a replacement automatically, and a different DINO/timm/HuggingFace conversion is not silently treated as the same backbone.

Repository code/model licensing is still pending rights-holder approval. Preparing a private adapter bundle does not assign a new open-source license or grant rights to redistribute the underlying photos or pretrained weights.
