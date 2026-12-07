"""Pool Tables 6–7 and draw Figures 7–10 (Section 7.3)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scripts.ccem_reviewer_checks import METHODS

from analysis.paths import Paths, dump, parser
from analysis.stats.tests import ENDPOINTS, aggregate, ci, read_json, records

MAIN = (*METHODS, "Equal", "CCEM")
MATCHED = (*(m + "_finish_density" for m in METHODS), "Equal", "CCEM")
LABELS = ("Grad-CAM++", "Ada-SISE", "SG-IG", "Equal fusion", "CCEM")


def paired(df):
    rows=[]
    if df.empty:
        return pd.DataFrame(columns=['cohort','branch','reference','metric','n','delta','ci_lo','ci_hi','p','p_holm'])
    for (cohort,branch,metric),g in df.groupby(['cohort','branch','metric']):
        wide=g.pivot(index='image_id',columns='method',values='value')
        if 'CCEM' not in wide:
            continue
        for ref in ['Equal','GradCAM++','Ada-SISE','IG_Smooth']:
            if ref not in wide:
                continue
            delta=(wide.CCEM-wide[ref]).dropna().to_numpy()
            mean,lo,hi,n=ci(delta)
            pv=float(wilcoxon(delta).pvalue) if n>1 and np.any(delta) else (1. if n else np.nan)
            rows.append(dict(cohort=cohort,branch=branch,reference=ref,metric=metric,n=n,
                             delta=mean,ci_lo=lo,ci_hi=hi,p=pv))
    out=pd.DataFrame(rows)
    out['p_holm']=np.nan
    # One prespecified raw/processing family per cohort: all branches, references and endpoints.
    for cohort,g in out.groupby('cohort'):
        order=g[g.p.notna()].sort_values('p').index
        vals=np.maximum.accumulate(np.minimum(1.,out.loc[order,'p'].to_numpy()*np.arange(len(order),0,-1)))
        out.loc[order,'p_holm']=vals
    return out


def table6(paths, rows):
    loc = records(paths, rows)
    loc = loc[loc.metric.isin((*ENDPOINTS, "Lift", "prevalence"))]
    frames = []
    for cohort, panel in (("pooled", loc), ("official_test", loc.query("split == 'test'"))):
        frames.append(aggregate(panel, ["method", "metric"]).assign(cohort=cohort))
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(paths.study / "table6.csv", index=False)
    weights = pd.DataFrame([read_json(paths.study / "localization" / f"{r['image_id']}.json")["weights"]
                            for r in rows])
    dump(paths.study / "weights.json", dict(mean=weights.mean().to_dict(),
         min=float(weights.min().min()), max=float(weights.max().max()),
         dominant_count=int(weights.max(axis=1).gt(.5).sum())))
    return summary


def table7(paths, rows):
    records = []
    for phase, methods in (("main", MAIN), ("matched", MATCHED)):
        for row in rows:
            image_id = row["image_id"]
            for method in methods:
                for baseline in ("blur", "inpaint", "zero"):
                    score = read_json(paths.faith / phase / image_id / f"{method}__{baseline}.json")
                    for metric in ("Del", "Ins", "OA"):
                        records.append(dict(phase=phase, method=method, baseline=baseline,
                                            metric=metric, value=score[metric]))
    summary = aggregate(pd.DataFrame(records), ["phase", "method", "baseline", "metric"])
    summary.to_csv(paths.faith / "table7.csv", index=False)
    return summary


def processing_summary(paths):
    processing = [read_json(path) for path in sorted((paths.study / "processing").glob("*.json"))]
    if processing:
        long = []
        runtime = []
        for row in processing:
            if not row["in_processing_panel"]:
                continue
            for cohort in ("pooled", "official_test") if row["split"] == "test" else ("pooled",):
                for branch, methods in row["metrics"].items():
                    for method, endpoints in methods.items():
                        faith = row["faith"].get(branch, {}).get(method, {})
                        for metric, value in {**endpoints, **faith}.items():
                            if metric not in ("curves", "zero_map"):
                                long.append(dict(cohort=cohort, image_id=row["image_id"],
                                                 branch=branch, method=method, metric=metric, value=value))
            seconds = row["seconds"]
            fusion = row["fusion_seconds"]["compact_full"]
            runtime.append(dict(seconds, fusion=fusion, total=sum(seconds.values()) + fusion))
        frame = pd.DataFrame(long)
        aggregate(frame, ["cohort", "branch", "method", "metric"]).to_csv(
            paths.study / "processing_summary.csv", index=False)
        paired(frame).to_csv(paths.study / "processing_paired.csv", index=False)
        dump(paths.study / "runtime.json", dict(n=len(runtime), median=pd.DataFrame(runtime).median().to_dict()))
    sanity = []
    for path in sorted((paths.study / "sanity").glob("*.json")):
        row = read_json(path)
        for branch, methods in row["similarity"].items():
            for method, endpoints in methods.items():
                for metric, value in endpoints.items():
                    sanity.append(dict(stage=row["stage"], branch=branch, method=method,
                                       metric=metric, value=value))
    if sanity:
        aggregate(pd.DataFrame(sanity), ["stage", "branch", "method", "metric"]).to_csv(
            paths.study / "randomization_summary.csv", index=False)


def figure7(plt, paths):
    data = pd.read_csv(paths.stats / "paired.csv").query("cohort == 'pooled' and family == 'primary'")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, comparator in zip(axes, ("Equal", "IG_Smooth")):
        panel = data.loc[data.comparator.eq(comparator)].set_index("metric").loc[list(ENDPOINTS[:5])]
        for i, row in enumerate(panel.itertuples()):
            ax.errorbar(row.delta, i, xerr=[[row.delta-row.ci_lo], [row.ci_hi-row.delta]],
                        fmt="o", color="tab:blue", mfc="tab:blue" if row.holm_p < .05 else "white")
        ax.axvline(0, color=".6", ls=":")
        ax.set(title=f"CCEM vs. {comparator}", xlabel="Paired mean difference",
               yticks=range(5), yticklabels=["EBPG", "AUPRC", "AUROC", "P@1%", "PG"])
        ax.invert_yaxis()
    fig.savefig(paths.figures / "figure7.pdf")
    plt.close(fig)


def figure8(plt, paths, cases):
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    fig, axes = plt.subplots(4, 6, figsize=(13, 9), layout="constrained")
    for index, row in enumerate(cases):
        image_id = row["image_id"]
        with np.load(paths.paper / "inputs" / f"{image_id}.npz") as d:
            rgb, mask = d["vis"], d["mask"]
        with np.load(paths.study / "maps" / f"{image_id}.npz") as maps:
            panels = [rgb, mask, *(maps[m] for m in (*METHODS, "CCEM"))]
        x, y, width, height = row["box"]
        for column, (ax, values) in enumerate(zip(axes[index], panels)):
            if column == 0:
                image = ax.imshow(values)
            elif column == 1:
                image = ax.imshow(values, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(rgb)
                image = ax.imshow(values, cmap="magma", alpha=np.where(values >= .05, .85, 0),
                                  vmin=0, vmax=1)
            ax.add_patch(plt.Rectangle((x, y), width, height, fill=False, ec="white"))
            inset = inset_axes(ax, width=f"{100 * 2.6 * width / rgb.shape[1]}%",
                               height=f"{100 * 2.6 * height / rgb.shape[0]}%", loc="upper right")
            if column >= 2:
                inset.imshow(rgb)
            inset.imshow(values, cmap=image.get_cmap(), alpha=image.get_alpha(), clim=image.get_clim())
            inset.set(xlim=(x, x + width), ylim=(y + height, y), xticks=[], yticks=[])
            ax.set(xticks=[], yticks=[])
        axes[index, 0].set_ylabel(row["label"])
    for ax, label in zip(axes[0], ("Fundus image", "Expert mask", *LABELS[:3], "CCEM")):
        ax.set_title(label)
    fig.savefig(paths.figures / "figure8.pdf", bbox_inches="tight")
    plt.close(fig)


def figure9(plt, paths):
    summary = pd.read_csv(paths.stats / "reliability.csv").query("metric == 'AUPRC'")
    methods = ["CCEM", "noF", "noA", "noC", "noT", "noP"]
    labels = ["CCEM", "Omit score change", "Omit agreement", "Omit compactness",
              "Omit containment", "Omit peak dominance", "Temperature sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained", sharey=True)
    for ax, cohort in zip(axes, ("pooled", "official_test")):
        points = summary.loc[summary.cohort.eq(cohort)].set_index("method")["mean"]
        ax.axvline(points["Equal"], color=".5", ls=":", label="Equal fusion")
        ax.scatter(points.loc[methods], range(6), color="tab:blue")
        sweep = points[points.index.str.startswith("tau") | points.index.eq("CCEM")]
        ax.hlines(6, sweep.min(), sweep.max(), color="tab:blue", lw=3)
        ax.set(title=cohort.replace("_", " ").title(), xlabel="Mean lesion AUPRC",
               yticks=range(7), yticklabels=labels, ylim=(6.6, -.6))
    axes[0].legend()
    fig.savefig(paths.figures / "figure9.pdf")
    plt.close(fig)


def pareto(points):
    return sorted((x, y) for x, y in points if not any(a >= x and b >= y and (a > x or b > y)
                                                      for a, b in points))


def figure10(plt, paths, loc, faith):
    loc = loc.query("cohort == 'pooled'").pivot(index="method", columns="metric", values="mean")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for col, baseline in enumerate(("blur", "inpaint", "zero")):
        oa = faith.query("baseline == @baseline and metric == 'OA'").set_index(["phase", "method"])["mean"]
        for i, metric in enumerate(("AUPRC", "EBPG")):
            ax = axes[i, col]
            ax.axhline(0, color=".5", ls=":")
            ax.axvline(loc.loc["Uniform", metric], color=".5", ls=":")
            for phase, methods, filled in (("main", MAIN, False), ("matched", MATCHED, True)):
                points = [(loc.loc[m, metric], oa.loc[(phase, name)]) for m, name in zip(MAIN, methods)]
                for k, ((x, y), label) in enumerate(zip(points, LABELS)):
                    color = f"C{k}"
                    ax.plot(x, y, "o", color=color, mfc=color if filled else "white",
                            label=label if filled and col == i == 0 else None)
                frontier = pareto(points)
                ax.step(*zip(*frontier), where="post", color=".4", ls="-" if filled else "--")
            ax.set(title=baseline.title(), xlabel=f"Lesion {metric}", ylabel="Faithfulness OA")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(paths.figures / "figure10.pdf")
    plt.close(fig)


def main():
    cli = parser(__doc__)
    cli.add_argument("step", choices=("tables", "figures", "examples", "processing"))
    cli.add_argument("--cases", type=Path, help="Four Figure 8 cases with image_id, label and [x,y,w,h] box")
    args = cli.parse_args()
    paths = Paths(args)
    if args.step == "processing":
        processing_summary(paths)
        return
    if args.step == "examples" and args.cases is None:
        cli.error("examples requires --cases")
    if args.step != "examples":
        rows = read_json(paths.paper / "manifest.json")
        loc, faith = table6(paths, rows), table7(paths, rows)
    if args.step != "tables":
        import matplotlib.pyplot as plt

        paths.figures.mkdir(parents=True, exist_ok=True)
        if args.step == "figures":
            figure7(plt, paths)
            figure9(plt, paths)
            figure10(plt, paths, loc, faith)
        if args.cases is not None:
            cases = read_json(args.cases)
            if len(cases) != 4:
                cli.error("Figure 8 requires four cases")
            figure8(plt, paths, cases)


if __name__ == "__main__":
    main()
