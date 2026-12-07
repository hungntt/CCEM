"""Cohort and image helpers for Sections 4.1 and 7.1–7.2."""

from pathlib import Path
import re
import pandas as pd
import numpy as np

BASELINE_CONFUSION = np.array([[14,0,0,0,0],[75,64,16,0,0],[0,3,12,0,0],[1,1,6,1,1],[0,0,2,0,2]])
EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

def map_messidor_label(label):
    label = str(label).strip().upper()
    if not re.fullmatch(r"R(?:[0-3]|4A?)", label):
        raise ValueError(f"Unrecognized MAPLES DR reference: {label!r}")
    return int(label[1])


def maples(paths):
    frames = [pd.read_csv(paths.maples_grades / split / "diagnosis.csv").assign(split=split)
              for split in ("train", "test")]
    frame = pd.concat(frames, ignore_index=True).rename(columns={"name": "id"})
    assert len(frame) == frame.id.nunique() == 198
    frame["grade"] = frame.DR.map(map_messidor_label)
    root = paths.maples_images
    frame["path"] = [next(str(root / (name + ext)) for ext in EXTENSIONS
                          if (root / (name + ext)).is_file()) for name in frame.id]
    return frame.sort_values("id").reset_index(drop=True)


def aptos(paths):
    folds = pd.read_csv(paths.aptos_folds)
    frame = folds.loc[folds.fold == 0].rename(columns={"id_code":"id","diagnosis":"grade"}).copy()
    assert len(frame) == 733
    frame["path"] = frame.id.map(lambda name: str(paths.aptos_images / (name + ".png")))
    return frame


def load_rgb(path):
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_slices(image):
    import cv2

    foreground = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > 7
    ys = np.flatnonzero(foreground.any(axis=1))
    xs = np.flatnonzero(foreground.any(axis=0))
    if not len(ys):
        return slice(None), slice(None)
    return slice(ys[0], ys[-1]+1), slice(xs[0], xs[-1]+1)


def messidor2(paths):
    frame = pd.read_csv(paths.grading / "messidor2_grades.csv")
    assert frame.id.nunique() == len(frame)
    assert frame.grade.between(0, 4).all()
    overlap = set(maples(paths).id)
    frame = frame.loc[~frame.id.isin(overlap)].copy()
    assert all(Path(path).is_file() for path in frame.path)
    return frame.sort_values("id").reset_index(drop=True)
