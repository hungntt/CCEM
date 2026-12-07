"""Quantify lesion composition and component size for Sections 4.2 and 7.2."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from analysis.grading.cohort import crop_slices, load_rgb, map_messidor_label, maples
from analysis.paths import MAPLES_FLAGS, Paths, parser

LESIONS = ("Microaneurysms","Hemorrhages","Exudates","CottonWoolSpots","Neovascularization")


def mask_areas(mask):
    import cv2

    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return stats[1:,cv2.CC_STAT_AREA]


def measure(paths):
    import cv2

    out = paths.grading / "lesion_resolution"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in maples(paths).itertuples():
        image = load_rgb(row.path)
        crop = crop_slices(image)
        shape = image.shape[:2]
        item = dict(id=row.id, grade=row.grade, split=row.split, width=shape[1], height=shape[0])
        for lesion in LESIONS:
            path = paths.maples_masks / row.split / lesion / (row.id + ".png")
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Missing or unreadable mask {path}")
            native = (raw > 127).astype(np.uint8)
            item[f"{lesion}_native_shape"] = f"{native.shape[0]}x{native.shape[1]}"
            cropped = native if native.shape == shape else cv2.resize(native,shape[::-1],interpolation=cv2.INTER_NEAREST)
            small = cv2.resize(cropped[crop], (600,600), interpolation=cv2.INTER_NEAREST)
            for name, mask in (("native",native),("600",small)):
                areas = mask_areas(mask)
                prefix = f"{lesion}_{name}"
                item.update({prefix+"_n":len(areas),prefix+"_area":int(areas.sum()),
                             prefix+"_median":float(np.median(areas)) if len(areas) else 0.})
        rows.append(item)
    features = pd.DataFrame(rows).set_index("id")
    config = json.loads((paths.grading/"baseline/config.json").read_text())
    scores = pd.read_csv(paths.grading/"baseline/scores.csv").set_index("id")
    features["prediction"] = np.searchsorted(config["thresholds"],scores.loc[features.index,"single"],side="right")
    features.to_csv(out/"features.csv")
    mild = features[(features.grade == 1) & features.prediction.isin([0,1])].copy()
    mild["under_call"] = mild.prediction == 0
    features_for_models = {}
    for scale in ("native","600"):
        features_for_models[scale] = [f"Microaneurysms_{scale}_n", f"Microaneurysms_{scale}_median",f"Hemorrhages_{scale}_n"]
    summary_columns = [f"Microaneurysms_{scale}_{unit}" for scale in ("native","600") for unit in ("n","area","median")]
    summary_columns += [f"Hemorrhages_{scale}_n" for scale in ("native","600")]
    summary = mild.groupby("prediction")[summary_columns].agg(["median","mean"])
    summary.to_csv(out/"group_summary.csv")
    models = {}
    for scale, columns in features_for_models.items():
        x = np.log1p(mild[columns].to_numpy())
        y = mild.under_call.to_numpy()
        rng = np.random.default_rng(42)
        def coeff(indices):
            scaler = StandardScaler().fit(x[indices])
            classifier = LogisticRegression(C=1, max_iter=1500, random_state=42)
            classifier.fit(scaler.transform(x[indices]), y[indices])
            return np.exp(classifier.coef_[0])
        estimates = coeff(np.arange(len(y)))
        bins = [np.flatnonzero(y==value) for value in (False,True)]
        ci = np.quantile([coeff(np.concatenate([rng.choice(b,size=len(b),replace=True) for b in bins]))
                          for _ in range(1000)], [.025,.975],axis=0).T
        models[scale] = dict(zip(columns,[[a,*b] for a,b in zip(estimates,ci.tolist())]))
    naive_lost = ((mild.Microaneurysms_native_n > 0) & (mild.Microaneurysms_600_n == 0))
    result = dict(n_by_prediction=mild.prediction.value_counts().sort_index().to_dict(),
                  odds_ratios=models, zero_after_resize=naive_lost.groupby(mild.prediction).sum().to_dict(),
                  mask_shape_mismatches={lesion:int(sum(features[f"{lesion}_native_shape"] !=
                                      features.height.astype(str)+"x"+features.width.astype(str))) for lesion in LESIONS})
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    (out/"config.json").write_text(json.dumps(dict(seed=42, bootstrap_draws=1000, conn=8, 
         threshold=127, mask_resize="nearest", model="descriptive L2 logistic on log1p standardized features",
         outcome="R1 predicted R0 vs R1 predicted R1; other predictions excluded"),indent=2))


def audit(paths):
    out = paths.grading / "labels"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train","test"):
        source = paths.maples_grades/split/"diagnosis.csv"
        df = pd.read_csv(source)
        counts[split] = dict(path=str(source), columns=df.columns.tolist(),
                             dr=df.DR.value_counts().sort_index().to_dict(),
                             me=df.ME.value_counts().sort_index().to_dict())
    for rejected in ("R6","R10","R4S","",None,"xR1"):
        try:
            map_messidor_label(rejected)
        except ValueError:
            continue
        raise AssertionError(f"Strict mapper accepted {rejected!r}")
    raw = pd.read_csv(paths.grading/"lesion_resolution/features.csv")
    r0 = raw[raw.grade == 0].copy()
    included = [f"{name}_native_n" for name in LESIONS]
    r0["has_paper_lesion"] = r0[included[:-1]].gt(0).any(axis=1)
    r0.to_csv(out/"r0_lesions.csv",index=False)
    score_data = pd.read_csv(paths.grading/"baseline/scores.csv").set_index("id")
    early = score_data[score_data.grade <= 1]
    excluded_r0 = set(r0.loc[r0.has_paper_lesion,"id"])
    concordant = early.loc[~early.index.isin(excluded_r0)]
    early_all = roc_auc_score(early.grade, early.single)
    early_clean = roc_auc_score(concordant.grade, concordant.single)
    report = dict(early_auc_all=early_all, early_auc_lesion_free_r0=early_clean,
                  lesion_free_r0_n=int(sum(concordant.grade==0)), splits=counts,r0=len(r0),r0_with_paper_lesions=int(r0.has_paper_lesion.sum()),
                  r0_by_lesion=r0[included].gt(0).sum().to_dict())
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    (out/"config.json").write_text(json.dumps(dict(grade_source="official split diagnosis.csv", 
                rejected_labels=["R6","R10","R4S","",None,"xR1"], paper_lesions=LESIONS[:-1]),indent=2))


def main():
    import cv2

    cli = parser(__doc__, *MAPLES_FLAGS)
    cli.add_argument("step", choices=("measure", "audit"))
    args = cli.parse_args()
    cv2.setNumThreads(1)
    {"measure": measure, "audit": audit}[args.step](Paths(args))


if __name__ == "__main__":
    main()
