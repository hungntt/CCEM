"""Build the ICDR-style reference for Section 7.2 and Figure 5."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from analysis.grading.cohort import maples
from analysis.paths import MAPLES_FLAGS, Paths, parser

FOLDERS = dict(MA="Microaneurysms", HE="Hemorrhages", EX="Exudates",
               CWS="CottonWoolSpots", NV="Neovascularization", disc="OpticDisc",
               macula="Macula")

def read_mask(path):
    import cv2

    if path.parent.name == "Macula" and not path.is_file():
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Unreadable mask: {path}")
    if mask.ndim == 3:
        if not np.array_equal(mask[..., 0], mask[..., 1]):
            raise ValueError(f"Unexpected color encoding: {path}")
        mask = mask[..., 0]
    return (mask != 0).astype(np.uint8)


def center(mask):
    import cv2

    if mask is None:
        return None
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] == 0:
        return None
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def measure(row, mask_root):
    import cv2

    masks = {k: read_mask(mask_root / row.split / folder / f"{row.id}.png")
             for k, folder in FOLDERS.items()}
    assert len({m.shape for m in masks.values() if m is not None}) == 1, row.id
    disc, macula = center(masks["disc"]), center(masks["macula"])
    disc_missing = disc is None
    if disc_missing:
        disc = (np.array(masks["HE"].shape[::-1])-1)/2
    axis = macula-disc if macula is not None else np.zeros(2)
    horizontal = np.linalg.norm(axis) < 1e-6
    if horizontal:
        axis = np.array([1., 0.])
    _, _, _, centers = cv2.connectedComponentsWithStats(masks["HE"], connectivity=8)
    offsets = centers[1:] - disc
    quadrant = (offsets @ axis >= 0).astype(int) + 2*(offsets @ [-axis[1], axis[0]] >= 0)
    counts = np.bincount(quadrant, minlength=4)
    present = {k: bool(masks[k].any()) for k in ("MA", "HE", "EX", "CWS", "NV")}
    grade = (4 if present["NV"] else 3 if np.min(counts) > 20 else
             2 if any(present[k] for k in ("HE", "EX", "CWS")) else int(present["MA"]))
    return dict(id=row.id, split=row.split, grade=row.grade, mask_grade=grade,
                **present, **{f"he_q{i}": int(n) for i, n in enumerate(counts)},
                disc_fallback=disc_missing, axis_fallback=horizontal)


def main():
    import cv2

    paths = Paths(parser(__doc__, *MAPLES_FLAGS).parse_args())
    cv2.setNumThreads(1)
    paths.grading.mkdir(parents=True, exist_ok=True)
    rows = maples(paths)
    pd.DataFrame(measure(row, paths.maples_masks) for row in rows.itertuples()).to_csv(
        paths.grading / "mask_reference.csv", index=False)


if __name__ == "__main__":
    main()
