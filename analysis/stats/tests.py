"""Compute paired bootstrap, Holm tests and reliability sensitivity for Figures 7 and 9 and Sections 6.4 and 7.3."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from scripts import ccem_reviewer_checks as audit

from analysis.explanation.metrics import Localization
from analysis.explanation.prepare import PAPER, runtime
from analysis.explanation.study import compact_maps
from analysis.grading.metrics import holm
from analysis.paths import Paths, dump, parser

ENDPOINTS = ("EBPG", "AUPRC", "AUROC", "P1", "PG", "PG_tol15")
FAITH_ENDPOINTS = ("Del", "Ins", "OA")


def ci(values,median=False):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    if len(a)==0:
        return (np.nan,np.nan,np.nan,0)
    stat=np.median if median else np.mean
    rng=np.random.default_rng(20261130)
    boot=stat(a[rng.integers(len(a),size=(2000,len(a)))],axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return float(stat(a)),float(lo),float(hi),len(a)


def aggregate(df,keys,value='value'):
    if df.empty:
        return pd.DataFrame(columns=keys+['mean','ci_lo','ci_hi','n'])
    rows=[]
    for key,g in df.groupby(keys,dropna=False,sort=True):
        if not isinstance(key,tuple):
            key=(key,)
        mean,lo,hi,n=ci(g[value])
        rows.append(dict(zip(keys,key),mean=mean,ci_lo=lo,ci_hi=hi,n=n))
    return pd.DataFrame(rows)


def read_json(path):
    return json.loads(path.read_text())


def records(paths, rows):
    output = []
    for row in rows:
        image_id, split = row["image_id"], row["split"]
        loc = read_json(paths.study / "localization" / f"{image_id}.json")
        for method, metrics in loc["metrics"].items():
            output.extend(dict(image_id=image_id, split=split, method=method, metric=key, value=value)
                          for key, value in metrics.items())
        for filename in sorted((paths.faith / "main" / image_id).glob("*.json")):
            rec = read_json(filename)
            output.extend(dict(image_id=image_id, split=split, method=rec["method"],
                               metric=f"{key}_{rec['baseline']}", value=rec[key])
                          for key in FAITH_ENDPOINTS)
    return pd.DataFrame(output)


def contrasts(frame, comparisons, endpoints):
    by_metric = {metric: frame.loc[frame.metric.eq(metric)].pivot(
        index="image_id", columns="method", values="value").reindex(frame.image_id.unique()) for metric in endpoints}
    output = []
    for reference, candidate in comparisons:
        for metric, wide in by_metric.items():
            delta = (wide[reference] - wide[candidate]).dropna().to_numpy()
            point, lo, hi, n = ci(delta)
            p = float(wilcoxon(delta).pvalue) if np.any(delta) else 1.
            output.append(dict(reference=reference, comparator=candidate, metric=metric,
                               n=n, delta=point, ci_lo=lo, ci_hi=hi, p=p))
    holm(output)
    return output


def primary_tests(paths, frame):
    rows = []
    for cohort, sample in (("pooled", frame), ("official_test", frame.query("split == 'test'"))):
        for family, methods, baselines, size in (
            ("primary", ("Equal", "IG_Smooth"), ("zero", "blur"), 24),
            ("extended", ("Equal", *audit.METHODS), ("zero", "blur", "inpaint"), 60),
        ):
            comparisons = [("CCEM", method) for method in methods]
            endpoints = ENDPOINTS + tuple(f"{metric}_{base}" for base in baselines
                                          for metric in FAITH_ENDPOINTS)
            result = contrasts(sample, comparisons, endpoints)
            assert len(result) == size
            rows.extend(dict(row, cohort=cohort, family=family, family_n=size) for row in result)
    pd.DataFrame(rows).to_csv(paths.stats / "paired.csv", index=False)


def cue_maps(R, d):
    raw, norm = [dict(zip(audit.METHODS, d[key])) for key in ("raw", "norm")]
    factors = {m: dict(zip(audit.FACTORS, map(float, f))) for m, f in zip(audit.METHODS, d["factors"])}

    def fuse(coef, tau):
        rel, weights = audit.weights_for(R, factors, coef, tau)
        return audit.fuse(R, norm, raw, d["rm"], weights, rel, 1., 1.5)

    coef = dict(zip(audit.FACTORS, PAPER))
    maps = {"CCEM": fuse(coef, .25), "Equal": fuse(coef, np.inf),
            "Prior_compact": compact_maps(R, {"prior": d["prior"]}, d["vis"])["prior"],
            "Prior_unfinished": d["prior"]}
    for factor in audit.FACTORS:
        reduced = coef.copy()
        reduced[factor] = 0.
        total = sum(reduced.values())
        maps["no" + factor] = fuse({k: v / total for k, v in reduced.items()}, .25)
    for tau in (.05, .1, .5, 1., 2.):
        maps[f"tau{tau:g}"] = fuse(coef, tau)
    return maps


def reliability(paths, rows):
    runtime_parts = runtime()
    R = SimpleNamespace(cv2=runtime_parts.cv2, core=runtime_parts.core, mu=runtime_parts.mu)
    records = []
    for row in rows:
        with np.load(paths.paper / "inputs" / f"{row['image_id']}.npz") as d:
            loc = Localization(R, d["mask"], d["fov"])
            for method, hm in cue_maps(R, d).items():
                records.extend(dict(image_id=row["image_id"], split=row["split"], method=method,
                                    metric=metric, value=value)
                               for metric, value in loc.metrics(hm).items() if metric in ENDPOINTS[:5])
    frame = pd.DataFrame(records)
    paired, summary = [], []
    for cohort, sample in (("pooled", frame), ("official_test", frame.query("split == 'test'"))):
        summary.append(aggregate(sample, ["method", "metric"]).assign(cohort=cohort))
        methods = [method for method in sample.method.unique() if method != "CCEM"]
        for family, selected in (
            ("prior_compact", ["Prior_compact"]),
            ("prior_unfinished", ["Prior_unfinished"]),
            ("reliability", [method for method in methods if not method.startswith("Prior_")]),
        ):
            result = contrasts(sample, [(method, "CCEM") for method in selected], ENDPOINTS[:5])
            paired.extend(dict(row, family=family, cohort=cohort, family_n=len(result)) for row in result)
    pd.concat(summary).to_csv(paths.stats / "reliability.csv", index=False)
    pd.DataFrame(paired).to_csv(paths.stats / "reliability_paired.csv", index=False)


def detected_vs_missed(paths, frame):
    source = paths.grading / "Paper_maples"
    scores = pd.read_csv(source / "scores.csv", dtype={"id": str}).set_index("id")
    thresholds = read_json(source / "config.json")["thresholds"]
    detected = scores.single.ge(thresholds[0]).rename("detected")
    mask = pd.read_csv(paths.grading / "mask_reference.csv", dtype={"id": str}).set_index("id")
    subset = frame.loc[frame.method.isin(["CCEM", "IG_Smooth"]) & frame.metric.isin(["AUPRC", "Lift"])]
    subset = subset.join(scores.grade, on="image_id", validate="many_to_one")
    subset = subset.join(detected, on="image_id", validate="many_to_one")
    subset = subset.join(mask.mask_grade, on="image_id", validate="many_to_one").query("grade > 0")
    strata = []
    for label, panel in (("detected", subset.loc[subset.detected]),
                         ("missed", subset.loc[~subset.detected]),
                         ("missed_ma_only", subset.loc[~subset.detected & subset.grade.eq(1)
                                                       & subset.mask_grade.eq(1)])):
        for (method, metric), group in panel.groupby(["method", "metric"]):
            point, lo, hi, n = ci(group.value, median=metric == "Lift")
            strata.append(dict(stratum=label, method=method, metric=metric, n=n, value=point, ci=[lo, hi]))
    lift = subset.query("method == 'CCEM' and metric == 'Lift'")
    test = mannwhitneyu(lift.loc[lift.detected, "value"], lift.loc[~lift.detected, "value"],
                        alternative="two-sided")
    dump(paths.stats / "detected_vs_missed.json", dict(strata=strata, mann_whitney_p=test.pvalue,
                                                    mann_whitney_u=test.statistic))


def main():
    cli = parser(__doc__)
    cli.add_argument("step", choices=("paired", "reliability", "detected"))
    args = cli.parse_args()
    paths = Paths(args)
    paths.stats.mkdir(parents=True, exist_ok=True)
    rows = read_json(paths.paper / "manifest.json")
    if args.step == "reliability":
        reliability(paths, rows)
    else:
        frame = records(paths, rows)
        (primary_tests if args.step == "paired" else detected_vs_missed)(paths, frame)


if __name__ == "__main__":
    main()
