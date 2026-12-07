"""Reproduce Table 4 and Figures 4–5 (Sections 7.1–7.2)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from analysis.grading.metrics import LABELS, calibration, evaluate, resamples, summarize
from analysis.paths import Paths, dump, parser

REPS = 2000

def qwk(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    denom = (y*y+p*p).mean(axis=-1)-2*y.mean(axis=-1)*p.mean(axis=-1)
    return np.divide(denom-((y-p)**2).mean(axis=-1), denom,
                     out=np.full_like(denom, np.nan), where=denom > 0)


def auc(y, scores):
    return roc_auc_score(y, scores) if y.any() and not y.all() else float("nan")


def compare(y, pred, baseline, scores, masks, original):
    stat = float(qwk(y, pred))
    delta = stat-float(qwk(y, baseline))
    rng = np.random.default_rng(42)
    qs, ds, exceed = [], [], 0
    for i in range(0, REPS, 100):
        sample = rng.integers(0, len(y), size=(min(REPS-i,100), len(y)))
        boot = qwk(y[sample], pred[sample])
        qs.extend(boot)
        ds.extend(boot-qwk(y[sample], baseline[sample]))
        swap = rng.random(sample.shape) < 0.5
        null = qwk(y, np.where(swap, pred, baseline))-qwk(y, np.where(swap, baseline, pred))
        exceed += np.count_nonzero(abs(null) >= abs(delta)-1e-12)
    matrix = np.bincount(y*5+pred, minlength=25).reshape(5, 5)
    neg, ref = y < 2, y >= 2
    over = (original == 1) & (pred >= 2)
    row = dict(n=len(y), qwk=stat, qwk_lo=np.nanquantile(qs,.025), qwk_hi=np.nanquantile(qs,.975),
               delta=delta, delta_lo=np.nanquantile(ds,.025), delta_hi=np.nanquantile(ds,.975),
               paired_p=(exceed+1)/(REPS+1), accuracy=np.mean(y==pred),
               ref_sens=np.mean(pred[ref]>=2), ref_spec=np.mean(pred[neg]<2),
               any_auc=auc(y>0,scores), ref_auc=auc(ref,scores),
               mild_to_zero=int(matrix[1,0]), mild_to_two=int(matrix[1,2]),
               original_mild_to_ref=int(over.sum()), confusion=json.dumps(matrix.tolist()))
    if masks is not None:
        row.update(over_consistent_ref=int((over & (masks >= 2)).sum()),
                   over_consistent_exact=int((over & (masks == pred)).sum()))
    return row


def load(paths, mode):
    directory = paths.grading / mode
    frame = pd.read_csv(directory / "scores.csv", dtype={"id": str}, float_precision="round_trip")
    config = json.loads((directory / "config.json").read_text())
    return frame, np.asarray(config["thresholds"])


def locked_table(frame, cuts):
    rows = {}
    for name, data in (("pooled", frame), ("official_test", frame.query("split == 'test'"))):
        y, score = data.grade.to_numpy(), data.single.to_numpy()
        pred = np.searchsorted(cuts, score, side="right")
        weights = resamples(len(y))
        matrix = confusion_matrix(y, pred, labels=range(5))
        rows[name] = dict(n=len(y), confusion=matrix.tolist(),
                          within_one=int(np.sum(abs(y - pred) <= 1)),
                          mild_to_zero=int(matrix[1, 0]), mild_n=int(matrix[1].sum()),
                          any_detected=int(np.sum((y > 0) & (pred > 0))),
                          any_sensitivity=float(np.mean(pred[y > 0] > 0)),
                          any_specificity=float(np.mean(pred[y == 0] == 0)),
                          **dict(zip(LABELS, map(summarize, evaluate(weights, y, score, pred).T))))
    return rows


def sensitivity(paths, frame, cuts):
    reference = pd.read_csv(paths.grading / "mask_reference.csv", dtype={"id": str}).set_index("id")
    mask = reference.loc[frame.id]
    assert np.array_equal(mask.grade, frame.grade)
    y, score, proxy = frame.grade.to_numpy(), frame.single.to_numpy(), mask.mask_grade.to_numpy()
    pred = np.searchsorted(cuts, score, side="right")
    train = frame.split.eq("train").to_numpy()
    test = ~train
    assert train.sum() == 138 and test.sum() == 60
    rows = {}
    weights = resamples(int(test.sum()))
    for name, ref in (("published", y), ("mask", proxy)):
        fitted = calibration(ref[train], score[train])
        adjusted = np.searchsorted(fitted, score, side="right")
        rows[name] = {
            "frozen": dict(zip(LABELS, map(summarize, evaluate(weights, ref[test], score[test], pred[test]).T))),
            "refit": dict(zip(LABELS, map(summarize, evaluate(weights, ref[test], score[test], adjusted[test]).T))),
            "paired_diagnostic": compare(ref[test], adjusted[test], pred[test], score[test], proxy[test], y[test]),
            "refit_published_r1_to_zero": int(np.sum(test & (y == 1) & (adjusted == 0))),
            "cutoffs": fitted.tolist(),
        }
    mild = y == 1
    ma = mild & (proxy == 1)
    other = mild & (proxy >= 2)
    counts = [[int(np.sum(group & (pred == 0))), int(np.sum(group & (pred != 0)))]
              for group in (ma, other)]
    odds, p = fisher_exact(counts)
    groups = []
    for group, (under, remaining) in zip(("MAPLES-DR R1, microaneurysms only",
                                         "MAPLES-DR R1, other lesions present"), counts):
        total = under + remaining
        ci = binomtest(under, total).proportion_ci(method="wilson")
        groups.append(dict(label=group, count=under, total=total, ci=[ci.low, ci.high]))
    rows["composition"] = dict(groups=groups, odds_ratio=odds, fisher_p=p,
                               proxy_r1_referable=int(other.sum()),
                               proxy_test_r1_referable=int((other & test).sum()),
                               proxy_test_referable=int((test & (proxy >= 2)).sum()),
                               ma_vs_r0_auc=auc(ma[ma | (y == 0)], score[ma | (y == 0)]))
    return rows


def source_metrics(frame, cuts):
    y = frame.grade.to_numpy()
    prediction = np.searchsorted(cuts, frame.tta, side="right")
    matrix = confusion_matrix(y, prediction, labels=range(5))
    return dict(n=len(y), accuracy=float(np.mean(y == prediction)),
                qwk=float(qwk(y, prediction)), confusion=matrix.tolist(),
                within_one=int(np.sum(abs(y - prediction) <= 1)),
                macro_f1=f1_score(y, prediction, average="macro"),
                weighted_f1=f1_score(y, prediction, average="weighted"))


def figure4(paths, source, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, label, row in zip(axes, ("a  APTOS selection fold", "b  MAPLES-DR"), (source, target)):
        matrix = np.asarray(row["confusion"])
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if fractions[i, j] > .55 else "black")
        ax.set(title=label, xlabel="Predicted grade", ylabel="Reference grade",
               xticks=range(5), yticks=range(5))
    paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures / "figure4.pdf")
    plt.close(fig)


def figure5(paths, composition, messidor):
    import matplotlib.pyplot as plt

    groups = composition["groups"] + [dict(label="Messidor-2 ICDR mild (microaneurysms only)",
        count=messidor["mild_undercalled"], total=messidor["mild_count"],
        ci=messidor["models"]["Paper"]["metrics"]["Mild to 0"]["ci"])]
    fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
    for i, group in enumerate(groups):
        point = group["count"] / group["total"]
        lo, hi = group["ci"]
        ax.barh(i, 100 * point, xerr=100 * np.array([[point-lo], [hi-point]]), capsize=3)
        ax.text(100 * point - 2, i, f"{point:.0%} ({group['count']}/{group['total']})",
                ha="right", va="center", color="white")
    ax.set(yticks=range(len(groups)), yticklabels=[g["label"] for g in groups],
           xlim=(0, 100), xlabel="Called no DR at the source cutoff (%)")
    ax.invert_yaxis()
    paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures / "figure5.pdf")
    plt.close(fig)


def main():
    cli = parser(__doc__)
    cli.add_argument("step", choices=("ranking", "sensitivity", "figures"))
    args = cli.parse_args()
    paths = Paths(args)
    if args.step == "sensitivity":
        frame, cuts = load(paths, "Paper_maples")
        results = sensitivity(paths, frame, cuts)
        dump(paths.grading / "sensitivity.json", results)
        return
    frame, cuts = load(paths, "Paper_maples")
    results = locked_table(frame, cuts)
    source = source_metrics(*load(paths, "aptos"))
    dump(paths.grading / "table4.json", results)
    dump(paths.grading / "aptos_metrics.json", source)
    if args.step == "figures":
        figure4(paths, source, results["pooled"])
        composition = json.loads((paths.grading / "sensitivity.json").read_text())["composition"]
        messidor = json.loads((paths.grading / "messidor2_metrics.json").read_text())["images"]
        figure5(paths, composition, messidor)


if __name__ == "__main__":
    main()
