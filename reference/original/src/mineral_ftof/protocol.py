from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

FOLDS = {
    "fold1": [
        "Copper", "Diopside", "Marcasite", "Pyrite",
        "Rhodochrosite", "Schorl", "Topaz", "Torbernite",
    ],
    "fold2": [
        "Agate", "Albite", "Azurite", "Chalcopyrite",
        "Elbaite", "Gold", "Halite", "Malachite",
    ],
    "fold3": [
        "Almandine", "Beryl", "Cassiterite", "Epidote",
        "Magnetite", "Opal", "Ruby", "Sphalerite",
    ],
}

ROLES = ("train_id", "calibration_id", "threshold_id", "test_id")
ROLE_CUTS = (0.80, 0.85, 0.90, 1.00)


def canonical_label(name: str) -> str:
    """Normalize only known spelling/case aliases; never merge mineral families."""
    aliases = {"gold": "Gold"}
    return aliases.get(name, name)


def source_group(path: Path) -> str:
    """Group filename variants such as 105651_0.jpg by their source identifier."""
    stem = path.stem
    left, sep, right = stem.rpartition("_")
    return left if sep and right.isdigit() else stem

