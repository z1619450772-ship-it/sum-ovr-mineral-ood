from __future__ import annotations

import numpy as np
import torch

from .prototype import l2_normalize


def predicted_class_knn_cosine(
    query_features,
    query_predictions,
    memory_features,
    memory_labels,
    classes: int,
    *,
    k: int = 50,
    chunk_size: int = 1024,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Return kth-neighbor similarity and nearest exemplar within predicted class."""
    query = l2_normalize(query_features).astype(np.float32, copy=False)
    memory = l2_normalize(memory_features).astype(np.float32, copy=False)
    predictions = np.asarray(query_predictions, dtype=np.int64)
    labels = np.asarray(memory_labels, dtype=np.int64)
    if predictions.ndim != 1 or len(predictions) != len(query):
        raise ValueError("Query features and predictions must have identical length")
    if labels.ndim != 1 or len(labels) != len(memory):
        raise ValueError("Memory features and labels must have identical length")
    if query.shape[1] != memory.shape[1]:
        raise ValueError("Query and memory feature dimensions differ")
    if classes < 2 or k < 1 or chunk_size < 1:
        raise ValueError("classes, k, and chunk_size must be positive")
    if np.any((predictions < 0) | (predictions >= classes)):
        raise ValueError("Query prediction outside known class range")
    if np.any((labels < 0) | (labels >= classes)):
        raise ValueError("Memory label outside known class range")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA kNN requested without a visible CUDA device")

    kth_scores = np.empty(len(query), dtype=np.float64)
    nearest_indices = np.empty(len(query), dtype=np.int64)
    counts = {}
    for class_index in range(classes):
        memory_indices = np.flatnonzero(labels == class_index)
        counts[class_index] = int(len(memory_indices))
        if len(memory_indices) < k:
            raise ValueError(
                f"Class {class_index} has {len(memory_indices)} < k={k} memory samples"
            )
        query_indices = np.flatnonzero(predictions == class_index)
        if not len(query_indices):
            continue
        class_memory = torch.as_tensor(memory[memory_indices], device=device)
        for start in range(0, len(query_indices), chunk_size):
            selected = query_indices[start : start + chunk_size]
            values = torch.as_tensor(query[selected], device=device) @ class_memory.T
            top_values, top_local = torch.topk(values, k=k, dim=1, largest=True)
            kth_scores[selected] = top_values[:, -1].cpu().numpy().astype(np.float64)
            nearest_indices[selected] = memory_indices[
                top_local[:, 0].cpu().numpy().astype(np.int64)
            ]
    return kth_scores, nearest_indices, counts
