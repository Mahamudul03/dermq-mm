"""Project paths, class taxonomy, and experiment configuration constants."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PAPER_DIR = PROJECT_ROOT / "paper"
DOCS_DIR = PROJECT_ROOT / "docs"

# Guard against broken external-drive cache env vars (e.g., HF_HOME=G:\model\cache when unmounted)
_hf_home = os.environ.get("HF_HOME", "")
if not _hf_home or not Path(_hf_home).drive or not Path(Path(_hf_home).drive + "\\").exists():
    _cache_dir = ARTIFACTS_DIR / "hf_cache"
    _cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(_cache_dir)
    os.environ["HF_HUB_CACHE"] = str(_cache_dir / "hub")

DEFAULT_DATASET_ROOT = Path(
    os.environ.get(
        "SKINDISNET_ROOT",
        r"E:\Research\Academic Project\SkinDisNet A Multi-Class Clinical Images and Metad\SkinDisNet A Multi-Class Clinical Images and Metad\SkinDisNet_2",
    )
)

CLASS_NAMES: tuple[str, ...] = (
    "Atopic Dermatitis",
    "Contact Dermatitis",
    "Eczema",
    "Scabies",
    "Seborrheic Dermatitis",
    "Tinea Corporis",
)

CLASS_SHORT: dict[str, str] = {
    "Atopic Dermatitis": "AD",
    "Contact Dermatitis": "CD",
    "Eczema": "EC",
    "Scabies": "SC",
    "Seborrheic Dermatitis": "SD",
    "Tinea Corporis": "TC",
}

FOLDER_BY_DIAGNOSIS: dict[str, str] = {
    "Atopic Dermatitis": "Atopic Dermatitis (AD)",
    "Contact Dermatitis": "Contact Dermatitis (CD)",
    "Eczema": "Eczema (EC)",
    "Scabies": "Scabies (SC)",
    "Seborrheic Dermatitis": "Seborrheic Dermatitis (SD)",
    "Tinea Corporis": "Tinea Corporis (TC)",
}

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

RANDOM_SEED = 42
N_FOLDS = 5
LOCKED_TEST_FRACTION = 0.20
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
