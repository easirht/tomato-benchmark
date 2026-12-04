"""Field (non-PlantVillage) test sets. TEST ONLY: models are never trained or tuned on these.

PlantDoc (Singh et al. 2020), tomato folders of the classification version (github.com/pratikkayal/PlantDoc-Dataset).
The mapping below was fixed BEFORE any model saw these images (confirmed by the author).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

IMG = {".jpg", ".jpeg", ".png", ".bmp"}

PLANTDOC_MAP = {
    "Tomato Early blight leaf": "early_blight",
    "Tomato Septoria leaf spot": "septoria_leaf_spot",
    "Tomato leaf": "healthy",                          # NB: field leaves labelled only 'leaf' may carry unlabelled symptoms
    "Tomato leaf bacterial spot": "bacterial_spot",
    "Tomato leaf late blight": "late_blight",
    "Tomato leaf mosaic virus": "mosaic_virus",
    "Tomato leaf yellow virus": "yellow_leaf_curl_virus",
    "Tomato mold leaf": "leaf_mold",
    "Tomato two spotted spider mites leaf": "spider_mites",   # only 2 images: reported separately, not in macro-F1
}
# our class with NO PlantDoc counterpart: target_spot (a model may still predict it; that counts as an error)
EXCLUDED_FROM_METRICS = {"spider_mites"}


def build_plantdoc_list(root: str | Path, class_names: list[str]) -> pd.DataFrame:
    """All PlantDoc tomato images (train/ and test/ folders; PlantDoc's own split is irrelevant because we never train on it)."""
    root = Path(root)
    rows, unmapped = [], []
    for split in ("train", "test"):
        base = root / split
        if not base.is_dir():
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir() and "omato" in p.name):
            if d.name not in PLANTDOC_MAP:
                unmapped.append(f"{split}/{d.name}")
                continue
            cls = PLANTDOC_MAP[d.name]
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in IMG:
                    rows.append({"rel_path": str(f.relative_to(root)), "class_name": cls, "label": class_names.index(cls),
                                 "source_split": split, "plantdoc_folder": d.name})
    assert not unmapped, f"tomato folders without a mapping (fix PLANTDOC_MAP): {unmapped}"
    assert rows, f"no tomato images found under {root}"
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", range(len(df)))
    return df
