# Method sources and adaptation boundaries

No copyrighted paper PDFs are redistributed. The links identify sources, not claims that this package exactly reproduces every original setting.

|Source|Role here|
|---|---|
|[DINOv2, Oquab et al.](https://arxiv.org/abs/2304.07193)|Pretrained visual representation; no new self-supervised pretraining|
|[LoRA, Hu et al., ICLR2022](https://arxiv.org/abs/2106.09685)|Low-rank Q/V adaptation; the vision placement/rank are project choices|
|[X-Mahalanobis, Wei et al., NeurIPS2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d033407a1a4b7a75cd5f9e4575ad9fb5-Abstract-Conference.html)|Transformer intermediate-layer mixing precedent; fixed equal coefficients, norm restoration and OvR are project adaptations, not a full X-Maha reproduction|
|[OVANet, Saito and Saenko, ICCV2021](https://arxiv.org/abs/2104.03344)|OvR and hardest-negative inspiration; not full domain-adaptation reproduction|
|[Outlier Exposure, Hendrycks et al., ICLR2019](https://arxiv.org/abs/1812.04606)|Auxiliary outliers and relative uniform targets; Sum-OvR also uses exposure|
|[Energy-based OOD, Liu et al., NeurIPS2020](https://arxiv.org/abs/2010.03759)|Energy score and bounded-energy target; local Train-ID margin scaling disclosed|
|[Breaking Down OOD Detection, Bitterwolf et al., ICML2022](https://proceedings.mlr.press/v162/bitterwolf22a.html)|Direct binary discrimination; capacity-matched MLP is a project control|
|[Rethinking OOD Detection on Imbalanced Data Distribution, Liu et al., NeurIPS2024](https://papers.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf)|Long-tail training/inference correction; frozen-feature adaptation only|
|[OpenOOD, Yang et al.](https://arxiv.org/abs/2210.07242)|Fair protocol and benchmark motivation; this is not an official OpenOOD dataset|
|[Mineral OOD identification, Ji et al., Minerals2024,14:627](https://doi.org/10.3390/min14060627)|Domain-system motivation; local ResNet/OCSVM system is a cross-backbone comparison|

Detailed local objective definitions are in `reference/original/` and `docs/METHOD.md`. Literature precedent motivates components; controlled experiments support this particular combination. Neither component age nor citation alone proves effectiveness.
