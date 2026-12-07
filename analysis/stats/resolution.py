"""Paired resolution ranking and score shifts for Section 7.2 and Figure 6."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json

import numpy as np
import pandas as pd

from analysis.grading.metrics import auc, qwk, resamples, summarize
from analysis.grading.analyze import load
from analysis.paths import Paths, dump, parser

SIZES = {600: "baseline", 768: "res768", 896: "res896"}
CONTRASTS = ((768, 600), (896, 600), (896, 768))


def ranking_metrics(frames, ma_only):
    base = frames[600]
    absolute, paired, shifts = [], [], []
    panels = (("pooled", np.ones(len(base), bool)), ("official_test", base.split.eq("test").to_numpy()))
    for panel, cohort in panels:
        for endpoint in ("any_DR", "R2plus", "MAonly_R1_vs_R0"):
            eligible = cohort.copy()
            if endpoint == "MAonly_R1_vs_R0":
                eligible &= (ma_only | base.grade.eq(0)).to_numpy()
            grades = base.grade.to_numpy()[eligible]
            labels = grades >= (2 if endpoint == "R2plus" else 1)
            weights = resamples(int(eligible.sum()))
            curves = {size: auc(weights, labels, frame.single.to_numpy()[eligible])
                      for size, frame in frames.items()}
            for size, values in curves.items():
                absolute.append(dict(panel=panel, endpoint=endpoint, resolution=size,
                                     n=int(eligible.sum()), positives=int(labels.sum()),
                                     negatives=int((~labels).sum()), **summarize(values)))
            for higher, lower in CONTRASTS:
                paired.append(dict(panel=panel, endpoint=endpoint, higher=higher, lower=lower,
                                   **summarize(curves[higher] - curves[lower])))
        for grade in sorted(base.grade.unique()):
            eligible = cohort & base.grade.eq(grade).to_numpy()
            if not eligible.any():
                continue
            for higher, lower in CONTRASTS:
                high, low = (frames[size].single.to_numpy()[eligible] for size in (higher, lower))
                delta = high - low
                weights = resamples(len(delta))
                shifts.append(dict(panel=panel, grade=int(grade), higher=higher, lower=lower,
                                   n=len(delta), mean_low=float(low.mean()), mean_high=float(high.mean()),
                                   **summarize(weights @ delta / weights.sum(axis=1))))
    return absolute, paired, shifts


def main():
    paths = Paths(parser(__doc__).parse_args())
    frames, configs = {}, {}
    for size, mode in SIZES.items():
        frame, _ = load(paths, mode)
        config = json.loads((paths.grading / mode / "config.json").read_text())
        frames[size], configs[size] = frame, config
        if size != 600:
            columns = ["id", "grade", "path", "split"]
            pd.testing.assert_frame_equal(frames[600][columns], frame[columns])
        assert config["input_size"] == size
        assert config["thresholds"] == configs[600]["thresholds"]
        assert config["checkpoint"] == configs[600]["checkpoint"]
        assert config["views"] == ["single"] and config["fp16_autocast"] is False
    composition = pd.read_csv(paths.grading / "mask_reference.csv", dtype={"id": str}).set_index("id")
    base = frames[600]
    ma_only = base.grade.eq(1) & base.id.map(composition.mask_grade).eq(1)
    assert ma_only.sum() == 37
    absolute, paired, shifts = ranking_metrics(frames, ma_only)
    dump(paths.stats / "resolution.json",
         dict(absolute=absolute, paired=paired, score_shifts=shifts, configs=configs))
    ordinal = ordinal_metrics({size: (frame, configs[size]["thresholds"])
                               for size, frame in frames.items()})
    dump(paths.stats / "resolution_grades.json", ordinal)
    figure6(paths, ordinal, paired)


def ordinal_metrics(samples):
    panels = {}
    frame, _ = samples[600]
    for name, eligible in (("pooled", np.ones(len(frame), bool)),
                           ("official_test", frame.split.eq("test").to_numpy())):
        grades = frame.grade.to_numpy()[eligible]
        n = len(grades)
        counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
        weights = np.vstack((np.ones(n, dtype=int), counts))
        by_size, accuracy = {}, {}
        for size, (data, cuts) in samples.items():
            pd.testing.assert_series_equal(frame.id, data.id)
            pred = np.searchsorted(cuts, data.single.to_numpy()[eligible], side="right")
            accuracy[size] = (weights @ (grades == pred)) / n
            by_size[size] = dict(accuracy=summarize(accuracy[size]),
                                 qwk=summarize(qwk(weights, grades, pred)))
        for size in (768, 896):
            by_size[size]["accuracy_gain"] = summarize(accuracy[size] - accuracy[600])
        panels[name] = by_size
    return panels


def figure6(paths, ordinal, paired):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    sizes = [600, 768, 896]
    for ax, metric in zip(axes[:2], ("accuracy", "qwk")):
        for cohort, data in ordinal.items():
            summaries = [data[size][metric] for size in sizes]
            points = np.array([x["point"] for x in summaries])
            lo, hi = np.array([x["ci"] for x in summaries]).T
            ax.errorbar(sizes, points, yerr=[points-lo, hi-points], marker="o",
                        capsize=3, label=cohort.replace("_", " "))
        ax.set(title=metric.upper() if metric == "qwk" else "Accuracy",
               xlabel="Input size (px)", xticks=sizes)
    axes[0].legend()
    ax = axes[2]
    for endpoint, label in (("any_DR", "Any DR"), ("MAonly_R1_vs_R0", "MA-only R1 vs R0")):
        values = [x for x in paired if x["panel"] == "pooled" and x["endpoint"] == endpoint
                  and x["lower"] == 600]
        points = np.array([0., *(x["point"] for x in values)])
        lo, hi = np.array([[0., 0.], *(x["ci"] for x in values)]).T
        ax.errorbar(sizes, points, yerr=[points-lo, hi-points], marker="o", capsize=3, label=label)
    ax.set(title="AUROC gain over 600 px", xlabel="Input size (px)", xticks=sizes)
    ax.legend()
    paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures / "figure6.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
