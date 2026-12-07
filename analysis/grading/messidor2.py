"""Prepare the Messidor-2 cohort and reproduce Table 5 and Figure 5 (Section 7.1.3)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix

from analysis.grading.cohort import crop_slices, load_rgb, maples
from analysis.grading.metrics import LABELS, evaluate, resamples, summarize
from analysis.paths import MAPLES_FLAGS, MESSIDOR_FLAGS, Paths, dump, parser

OPERATING = ("Sens. at ≥90% spec.", "Sens. at ≥95% spec.",
             "Spec. at ≥90% sens.", "Spec. at ≥95% sens.")


def thumb(path):
    import cv2

    image = load_rgb(path)
    return cv2.resize(image[crop_slices(image)],(36,36),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def prepare(paths):
    import cv2

    paths.grading.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    grades_path = paths.krause_labels
    grades = pd.read_csv(grades_path)
    grades["id"] = grades.image_id.map(lambda f:Path(f).stem)
    assert grades.id.nunique() == len(grades) == 1748
    files = {p.stem:p for p in paths.messidor_images.iterdir() if p.is_file() and p.suffix.lower() in {".png",".jpg"}}
    assert set(files) == set(grades.id)
    pairs = pd.read_csv(paths.messidor_pairs,sep=";")
    pair_id = {Path(value.strip()).stem: i for i,row in enumerate(pairs.itertuples(index=False,name=None))
               for value in row}
    assert set(pair_id) == set(files)
    grades["pair"] = grades.id.map(pair_id)
    grades["path"] = grades.id.map(lambda name: str(files[name]))
    grades["grade"] = grades.adjudicated_dr_grade
    maples_rows = maples(paths)
    maples_ids = set(maples_rows.id)
    same_id = set(grades.id) & maples_ids
    # Screen renamed copies by normalized RGB thumbnail correlation across both
    # available file encodings. Extremely similar pairs are excluded conservatively.
    refs = [(name,p) for name in maples_rows.id for ext in (".png",".tif")
            if (p := paths.maples_images/(name+ext)).is_file()]
    comparison_ids = sorted(set(files)-same_id)
    refs_data = np.stack([thumb(p) for _,p in refs])
    targets = np.stack([thumb(files[name]) for name in comparison_ids])
    distance = cdist(targets,refs_data,metric="correlation")
    closest = distance.argmin(axis=1)
    nearest = pd.DataFrame({"id":comparison_ids,
         "nearest_maples_id":[refs[j][0] for j in closest],
         "nearest_maples_file":[str(refs[j][1]) for j in closest],
         "correlation":[1-distance[i,j] for i,j in enumerate(closest)]})
    aliases = set(nearest.loc[nearest.correlation >= .995, "id"])
    nearest.sort_values("correlation",ascending=False).to_csv(paths.grading/"messidor2_nearest_maples.csv",index=False)
    included = (grades.adjudicated_gradable == 1) & ~grades.id.isin(same_id | aliases)
    assert grades.loc[included,"grade"].between(0,4).all()
    grades.loc[included,["id","grade","pair","path"]].astype({"grade":int}).to_csv(paths.grading/"messidor2_grades.csv",index=False)
    config = dict(source="Google Brain Messidor-2 DR Grades, CSV recovered from BloodAxe mirror",
            n_files=len(files), n_ungradable=int(sum(grades.adjudicated_gradable != 1)),
            excluded_shared_id=sorted(same_id), excluded_thumbnail_alias=sorted(aliases),
            correlation_threshold=.995, thumb_side=36, science_cohort=int(included.sum()),
            count_by_grade=grades.loc[included,"grade"].value_counts().sort_index().to_dict())
    (paths.grading/"messidor2_manifest_config.json").write_text(json.dumps(config,indent=2))
    print({k:v if not isinstance(v,list) else len(v) for k,v in config.items()})


def operating_points(weights, truth, scores):
    """Empirical, attainable ROC endpoints and their score cutoffs, preserving ties."""
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    ordered = weights[:, order]
    tp = np.column_stack([np.zeros(len(weights)), np.add.reduceat(ordered * truth[order], starts, axis=1).cumsum(axis=1)])
    fp = np.column_stack([np.zeros(len(weights)), np.add.reduceat(ordered * ~truth[order], starts, axis=1).cumsum(axis=1)])
    assert (tp[:, -1] > 0).all() and (fp[:, -1] > 0).all()
    sens = tp / tp[:, -1:]
    spec = 1 - fp / fp[:, -1:]
    thresholds = np.r_[np.inf, scores[order][starts]]
    vals = {}
    for floor, name in zip((90, 95, 90, 95), OPERATING):
        if name.startswith("Sens"):
            idx = (100 * fp <= (100 - floor) * fp[:, -1:]).sum(axis=1) - 1
            value = sens[np.arange(len(weights)), idx]
            # Keep highest specificity among equally sensitive rules.
            idx = (sens >= value[:, None]).argmax(axis=1)
        else:
            idx = (100 * tp >= floor * tp[:, -1:]).argmax(axis=1)
            value = spec[np.arange(len(weights)), idx]
        cutoff = thresholds[idx[0]]
        vals[name] = dict(**summarize(value), cutoff=float(cutoff) if np.isfinite(cutoff) else None,
                          sensitivity=float(sens[0, idx[0]]), specificity=float(spec[0, idx[0]]))
    return vals


def panel(frame, cutoff, group=None, screening=False):
    if group is None:
        weights = resamples(len(frame))
    else:
        units, inverse = np.unique(frame[group], return_inverse=True)
        weights = resamples(len(units))[:, inverse]
    y = frame.grade.to_numpy()
    data = dict(n=len(frame), grades=np.bincount(y, minlength=5).tolist(), models={}, pairs=[])
    for model in ("Paper",):
        scores = frame[model].to_numpy()
        pred = frame[f"{model}_pred"].to_numpy()
        values = evaluate(weights, y, scores, pred)
        data["models"][model] = dict(metrics=dict(zip(LABELS, map(summarize, values.T))),
                                     confusion=confusion_matrix(y, pred, labels=range(5)).tolist(),
                                     ordinal_threshold=cutoff[model][1])
        if screening:
            data["models"][model]["roc_points"] = operating_points(weights, y >= 2, scores)
    return data


def analyze(paths):
    source = paths.grading / "Paper_messidor"
    frame = pd.read_csv(source / "scores.csv", float_precision="round_trip", dtype={"id": str}).sort_values("id")
    cutoffs = json.loads((source / "config.json").read_text())["thresholds"]
    frame["Paper"] = frame.single
    frame["Paper_pred"] = np.searchsorted(cutoffs, frame.Paper, side="right")
    sizes = frame.groupby("pair").size()
    assert sizes.value_counts().to_dict() == {2: 691, 1: 152}
    bilateral = frame.loc[frame.pair.isin(sizes[sizes == 2].index)]
    exams = bilateral.groupby("pair")[["grade", "Paper", "Paper_pred"]].max()
    image = panel(frame, {"Paper": cutoffs}, group="pair", screening=True)
    mild = frame.grade == 1
    image["mild_undercalled"] = int((mild & frame.Paper_pred.eq(0)).sum())
    image["mild_count"] = int(mild.sum())
    dump(paths.grading / "messidor2_metrics.json",
         {"images": image, "bilateral_exams": panel(exams, {"Paper": cutoffs}, screening=True)})


def main():
    cli = parser(__doc__, *MAPLES_FLAGS, *MESSIDOR_FLAGS)
    cli.add_argument("step", choices=("prepare", "metrics"))
    args = cli.parse_args()
    (prepare if args.step == "prepare" else analyze)(Paths(args))


if __name__ == "__main__":
    main()
