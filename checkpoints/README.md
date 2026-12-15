# Checkpoint contents

`adapters/seed2027.pt` and `seed3407.pt` contain only the project-trained Q/V LoRA tensors, original Teacher head, final equal12 OvR detector,36 labels and original-cohort threshold. No pretrained backbone, optimizer state, training-image cache, host-specific config or credentials are included.

Use `torch.load(..., map_location='cpu', weights_only=True)`. Each artifact is derived from already frozen research checkpoints, not newly trained by repository preparation. Original teacher/detector hashes, the exported adapter hash, the exact threshold, and the required pretrained backboneSHA are listed in `weights_index.json`.

The original external file is `dinov2_vitb14_pretrain.pth`; it is not included. Obtain it from the [official DINOv2 model distribution](https://github.com/facebookresearch/dinov2#pretrained-models) under its terms and check its SHA before inference. The code does not download a replacement automatically, and a different DINO/timm/HuggingFace conversion is not silently treated as the same backbone.

## Comparison heads

`adapters/controls/seed{2027,3407}/` contains ten final head state dictionaries per Teacher. Each is a CPU tensor-only export of epoch 50, not a stand-alone classifier, resume checkpoint or drop-in replacement for the main adapter. Load with `torch.load(path, map_location="cpu", weights_only=True)`. Use the corresponding seed's backbone, LoRA and naming head. [The index](controls_index.json) maps each head to its feature route, score keys, threshold group and source/export hashes. Several score definitions can reuse one head.

For `last`, use the last CLS; for `equal`, use the normalized equal-12 mixture rescaled by the last CLS norm. For the strong controls see [BaselineHead and head_scores](../reference/original/supplements/strong_baselines_v1/baseline_methods.py). For matched OE, use MSP or energy as indexed, not the OvR sigmoid rule. Thresholds are score- and seed-specific in [frozen_thresholds.json](../configs/frozen_thresholds.json). See [tests](../tests/test_controls.py) for loading checks.

Making the adapter bundle available does not assign a new open-source license or grant rights to redistribute the underlying photos or pretrained weights.
