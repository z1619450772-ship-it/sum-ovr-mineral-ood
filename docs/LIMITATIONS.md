# Claims, costs and limitations

- Main claim: improved unknown rejection and combined open-set performance on the current long-tailed mineral-photo protocol at similar aggregate known acceptance. Not a universal SOTA, a chemical identification assay, or discovery of a new mineral.
- New strong controls reduce macro FAR to about25%–26%, versus60.46% for matched OE-MSP. Sum-OvR18.92% remains lower, but the41.54pp OE gap must not be described as the gap to all stronger methods.
- Energy-bounded has slightly better tail correct-and-accepted (74.76% versus74.37%). Prior normalization raises tail retention while worsening FAR. Preserve these tradeoffs and the negative uniform-only result.
- Frozen-feature adaptations are not full original-paper end-to-end reproductions. MLP capacity control changes both structure and training organization, so it cannot attribute the entire difference to expert count.
- Stage-B fixed50 epochs is a budget choice, not proof all losses converged. Paired development50/75/100 results are included; do not select a formal-test best epoch after inspecting outcomes.
- The test gallery has historical exposure. The strong supplement was specified after development, with models/ID thresholds fixed before supplemental scoring; it is a retrospective comparison, not first blind evaluation.
- Strict-cohort sensitivity is not independent-source validation. No current external-gallery generalization claim is made. Historical v24 is not merged into the current main protocol.
- Catalog label isolation, byte hashes and filename grouping do not establish mineral-species isolation, physical-specimen independence or correct material labels. Photos may show mixtures, matrix and variable appearance.
- Conditional bootstrap intervals fix models, thresholds and current OOD labels and resample filename groups. They are not training uncertainty or specimen-level inferential guarantees; multiplicity is not corrected.
- Layer contribution sums explain fixed-expert logit arithmetic. They do not identify a physical property or prove a causal reason for a decision.
