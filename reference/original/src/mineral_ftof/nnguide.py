from __future__ import annotations

import numpy as np
import torch

from .prototype import l2_normalize


def nnguide_score(
    query_features,
    query_confidence,
    memory_features,
    memory_confidence,
    *,
    k: int = 10,
    chunk_size: int = 1024,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official-form NNGuide score with auditable nearest exemplar indices.

    Memory vectors are L2-normalized and scaled by their classifier confidence.
    For each normalized query, guidance is the mean of its top-k inner products;
    the returned ID score is query confidence times guidance.
    """
    query = l2_normalize(query_features).astype(np.float32, copy=False)
    memory = l2_normalize(memory_features).astype(np.float32, copy=False)
    query_confidence = np.asarray(query_confidence, dtype=np.float32)
    memory_confidence = np.asarray(memory_confidence, dtype=np.float32)
    if query.ndim != 2 or memory.ndim != 2 or query.shape[1] != memory.shape[1]:
        raise ValueError("Query and memory must be compatible feature matrices")
    if query_confidence.shape != (len(query),):
        raise ValueError("Query confidence must have one value per query")
    if memory_confidence.shape != (len(memory),):
        raise ValueError("Memory confidence must have one value per memory sample")
    if not np.all(np.isfinite(query_confidence)) or not np.all(
        np.isfinite(memory_confidence)
    ):
        raise ValueError("NNGuide confidences must be finite")
    if np.any(query_confidence < 0) or np.any(memory_confidence < 0):
        raise ValueError("NNGuide requires non-negative ID confidences")
    if k < 1 or k > len(memory) or chunk_size < 1:
        raise ValueError("Invalid k or chunk_size")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA NNGuide requested without a visible CUDA device")

    scaled_memory = torch.as_tensor(
        memory * memory_confidence[:, None], device=device
    )
    scores = np.empty(len(query), dtype=np.float64)
    guidance = np.empty(len(query), dtype=np.float64)
    nearest_indices = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk_size):
        stop = min(start + chunk_size, len(query))
        query_tensor = torch.as_tensor(query[start:stop], device=device)
        similarities = query_tensor @ scaled_memory.T
        top_values, top_indices = torch.topk(
            similarities, k=k, dim=1, largest=True, sorted=True
        )
        current_guidance = top_values.mean(dim=1).cpu().numpy()
        guidance[start:stop] = current_guidance.astype(np.float64)
        scores[start:stop] = (
            query_confidence[start:stop] * current_guidance
        ).astype(np.float64)
        nearest_indices[start:stop] = top_indices[:, 0].cpu().numpy().astype(np.int64)
    return scores, guidance, nearest_indices
