from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label_idx"] = int(row["label_idx"])
        row["bytes"] = int(row["bytes"])
    return rows


def deterministic_limit(rows: list[dict], limit_per_label: int | None, namespace: str) -> list[dict]:
    if not limit_per_label or limit_per_label <= 0:
        return list(rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    selected: list[dict] = []
    for label, items in sorted(groups.items()):
        items = sorted(
            items,
            key=lambda r: hashlib.sha256(f"{namespace}\0{r['relative_path']}".encode()).digest(),
        )
        selected.extend(items[:limit_per_label])
    return selected


class ManifestImageDataset(Dataset):
    def __init__(self, data_root: Path, rows: list[dict], transform):
        self.data_root = data_root
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.data_root / row["relative_path"]
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to decode {path}: {exc}") from exc
        return self.transform(image), row["label_idx"], row["label"], row["relative_path"]

