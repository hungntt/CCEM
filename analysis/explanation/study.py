"""Evaluate localization, processing and parameter randomization for Table 6 and Section 7.3."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import time
from pathlib import Path
import zlib

import numpy as np
from scripts import ccem_reviewer_checks as audit

from analysis.explanation.metrics import Localization, with_lift
from analysis.explanation.prepare import PAPER, build_model, fusion, runtime, save_inputs
from analysis.paths import Paths, dump, parser

SEED = 20261130
METHODS = audit.METHODS


def synchronize(R, x):
    if x.is_cuda:
        R.torch.cuda.synchronize(x.device)


def compact_maps(R, maps, vis):
    return {name: R.mu.final_compact_xai_map(hm, vis, keep_percentile=94., gamma=2.5,
                                            blur_sigma=.6, use_lesion_prior=True,
                                            suppress_optic_disc=True)
            for name, hm in maps.items()}


def metric(R, hm, mask, fov):
    hm = np.maximum(np.nan_to_num(hm), 0).astype(np.float32)
    loc = Localization(R, mask.astype(bool), fov.astype(bool))
    out = with_lift(loc, hm)
    out['SoftPG'] = float(R.core.soft_pointing_game(hm, mask))
    out['DistancePG'] = float(np.mean(np.exp(-loc.dist[hm == hm.max()] / 20)))
    out['TopKPG_1'] = float(R.core.topk_pointing_game(hm, mask, top_percent=1))
    out['zero_map'] = bool(hm.max() <= 1e-8)
    # Constant zero maps remain constant rankings; no arbitrary hot pixel.
    return out


def controls(d, image_id):
    fov = d['fov'].astype(bool)
    yy, xx = np.indices(fov.shape, dtype=np.float32)
    cx, cy = (fov.shape[1] - 1) / 2, (fov.shape[0] - 1) / 2
    rng = np.random.default_rng([SEED, zlib.crc32(image_id.encode())])
    maps = {'Uniform_canvas': np.ones_like(xx), 'Uniform_FOV': fov.astype(np.float32),
            'Uniform_retina': d['rm'].astype(np.float32),
            'Random_canvas': rng.random(fov.shape, dtype=np.float32)}
    maps['Random_FOV'] = maps['Random_canvas'] * fov
    for sigma in (.15, .25, .40):
        g = np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*(sigma*fov.shape[1])**2))
        maps[f'Gaussian_{sigma:.2f}_canvas'] = g
        maps[f'Gaussian_{sigma:.2f}_retina'] = g * d['rm']
    return maps


def generate(R, model, x, image_id):
    """Core outputs before the shared lesion prior/disc/compactness pipeline.

    SG-IG uses 16 noise samples and 24 path steps for the processing diagnostic.
    Common noise for all randomized states isolates parameter changes.
    """
    from explanation.explainer.gradcampp import CompactGradCAMPlusPlus
    from explanation.explainer.adasise import AdaSISE, select_adasise_target_layers
    from explanation.explainer.smoothig import IntegratedGradientsSmoothGradXAI
    torch = R.torch
    maps, times, debug = {}, {}, {}
    synchronize(R, x)
    start = time.monotonic()
    cam = CompactGradCAMPlusPlus(model, use_cbam=True)
    maps[METHODS[0]], _ = cam.generate_heatmap(x, target_class=0)
    synchronize(R, x)
    times[METHODS[0]] = time.monotonic()-start
    debug['gradcam_fallback'] = cam.last_fallback_reason
    cam.cam_explainer.activations_and_grads.release()
    cam.gradcam_fallback.activations_and_grads.release()
    del cam
    start = time.monotonic()
    ada = AdaSISE(model, (600,600), select_adasise_target_layers(model,'lesion'),
                  gpu_batch=1, device=str(x.device), score_mode='raw', gradient_score_mode='raw')
    maps[METHODS[1]], _, debug['adasise'] = ada.generate_heatmap(x, target_class=0, return_debug=True)
    for h in ada.handles:
        h.remove()
    del ada
    synchronize(R, x)
    times[METHODS[1]] = time.monotonic()-start
    start = time.monotonic()
    torch.manual_seed(SEED + zlib.crc32(image_id.encode()))
    ig = IntegratedGradientsSmoothGradXAI(model, device=str(x.device), nt_samples=16, n_steps=24,
              stdevs=.1, nt_type='smoothgrad_sq', attribution_mode='abs', internal_batch_size=1,
              nt_batch_size=1, blur=True, blur_ksize=15)
    maps[METHODS[2]], _ = ig.generate_heatmap(x, target_class=0, baseline=None, internal_batch_size=1)
    del ig
    synchronize(R, x)
    times[METHODS[2]] = time.monotonic()-start
    return {k:audit.to_eval_map(R,v) for k,v in maps.items()}, times, debug


def fusion_maps(R, model, x, singles, d):
    start = time.monotonic()
    raw,norm,rm,factors = audit.compute_factors(R,model,x,singles,d['rm'])
    out = dict(singles)
    weights = {}
    for name,tau in [('Equal',np.inf),('CCEM',.25)]:
        rel,w = audit.weights_for(R,factors,audit.PAPER_COEF,tau)
        out[name] = audit.to_eval_map(R,audit.fuse(R,norm,raw,rm,w,rel,1.,1.5))
        weights[name] = w
    synchronize(R, x)
    return out,weights,time.monotonic()-start


def branches(R, model, x, raw, d):
    mu = R.mu
    vis = np.clip(x.detach().cpu().numpy()[0].transpose(1,2,0)*[.229,.224,.225]+[.485,.456,.406],0,1).astype(np.float32)
    variants = {}
    all_weights = {}
    fusion_seconds = {}
    for branch,prior,disc in [('raw',None,None),('compact_no_prior_no_disc',False,False),
                              ('compact_prior_no_disc',True,False),('compact_full',True,True)]:
        singles = raw if branch=='raw' else {
            k:mu.final_compact_xai_map(v,vis,keep_percentile=94.,gamma=2.5,blur_sigma=.6,
                 use_lesion_prior=prior,suppress_optic_disc=disc) for k,v in raw.items()}
        maps, weights, sec = fusion_maps(R,model,x,singles,d)
        variants[branch], all_weights[branch], fusion_seconds[branch] = maps,weights,sec
    return variants,all_weights,fusion_seconds


def reset_module(torch,module):
    # Reset primitive layers only, including BN affine parameters and running stats.
    for m in module.modules():
        if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear,torch.nn.BatchNorm2d)):
            m.reset_parameters()


def randomize(R, model, x, image_id, d, original):
    torch = R.torch
    from scipy.stats import spearmanr
    from analysis.explanation.map_similarity import ssim as structural_similarity
    groups = [('head',[model.head]),('head_cbam',[model.cbam]),
              ('head_cbam_top',[model.encoder.conv_head,model.encoder.bn2,model.encoder.blocks[-1]]),
              ('all',[model.encoder])]
    rerun, _, _ = generate(R, model, x, image_id)
    rerun, _, _ = branches(R, model, x, rerun, d)
    states = [("repeat_trained", rerun)]
    for index, (stage, modules) in enumerate(groups):
        torch.manual_seed(SEED + 1000 + index)
        for module in modules:
            reset_module(torch, module)
        model.eval()
        raw, _, _ = generate(R, model, x, image_id)
        maps, _, _ = branches(R, model, x, raw, d)
        states.append((stage, maps))
    records = []
    for stage,maps in states:
        similarity = {}
        for branch in original:
            similarity[branch] = {}
            for method in original[branch]:
                a,b = original[branch][method],maps[branch][method]
                a,b = a/max(float(a.max()),1e-8),b/max(float(b.max()),1e-8)
                # Full canvas and FOV-only ranks expose shared background agreement.
                fov = d['fov'].astype(bool)
                similarity[branch][method] = dict(
                    SSIM=float(structural_similarity(a,b,data_range=1.)),
                    Spearman=float(spearmanr(a.ravel(),b.ravel()).statistic),
                    Spearman_FOV=float(spearmanr(a[fov],b[fov]).statistic),
                    zero_original=bool(a.max()<=1e-8),zero_random=bool(b.max()<=1e-8))
        records.append(dict(image_id=image_id, stage=stage, similarity=similarity))
    return records


def paper_maps(R, d):
    maps = dict(zip(METHODS, d["singles"]))
    maps["Equal"] = fusion(R, d, PAPER, np.inf)
    maps["CCEM"] = fusion(R, d, PAPER, .25)
    return maps


def localization(R, paths, rows):
    for row in rows:
        image_id = row["image_id"]
        with np.load(paths.paper / "inputs" / f"{image_id}.npz") as d:
            maps = paper_maps(R, d)
            controls_by_name = controls(d, image_id)
            maps["Uniform"] = controls_by_name["Uniform_canvas"]
            maps["Center"] = controls_by_name["Gaussian_0.25_canvas"]
            maps["Prior_compact"] = compact_maps(R, {"prior": d["prior"]}, d["vis"])["prior"]
            metrics = {name: metric(R, hm, d["mask"], d["fov"]) for name, hm in maps.items()}
            metrics.update({name: metric(R, hm, d["mask"], d["fov"])
                            for name, hm in controls_by_name.items()})
            factors = {m: dict(zip(audit.FACTORS, map(float, f)))
                       for m, f in zip(METHODS, d["factors"])}
            _, weights = audit.weights_for(R, factors, audit.PAPER_COEF, .25)
            save_inputs(paths.study / "maps" / f"{image_id}.npz", **maps)
            dump(paths.study / "localization" / f"{image_id}.json",
                 dict(row, metrics=metrics, weights=weights))


def processing(R, paths, rows, panel=None):
    from analysis.explanation.faithfulness import Scorer11

    torch = R.torch
    torch.manual_seed(SEED)
    model = build_model(R, paths.checkpoint)
    device = next(model.parameters()).device
    rows = sorted(rows, key=lambda row: row["image_id"])
    indices = np.random.default_rng(SEED).choice(len(rows), size=8, replace=False)
    selected = [rows[i] for i in sorted(indices)]
    dump(paths.study / "sanity_manifest.json", selected)
    if panel is not None:
        if len(panel) != len(set(panel)) or not set(panel) <= {row["image_id"] for row in rows}:
            raise ValueError("The processing panel must contain unique IDs from the locked cohort")
        rows = [row for row in rows if row["image_id"] in panel or row in selected]
    for row in selected + [row for row in rows if row not in selected]:
        image_id = row["image_id"]
        with np.load(paths.paper / "inputs" / f"{image_id}.npz") as d:
            x = torch.from_numpy(d["x"]).to(device).contiguous(memory_format=torch.channels_last)
            raw, seconds, debug = generate(R, model, x, image_id)
            maps, weights, fusion_seconds = branches(R, model, x, raw, d)
            metrics = {branch: {name: metric(R, hm, d["mask"], d["fov"])
                                for name, hm in variants.items()} for branch, variants in maps.items()}
            scorer = Scorer11(R, model, x, torch.zeros_like(x), 1, False)
            fractions = np.linspace(0, 1, 11)
            faith = {}
            for branch in ("raw", "compact_no_prior_no_disc", "compact_full", "controls"):
                variants = controls(d, image_id) if branch == "controls" else maps[branch]
                curves = scorer.score_maps(list(variants.values()), fractions, image_id)
                faith[branch] = {}
                for name, curve in zip(variants, curves):
                    deletion, insertion = np.trapezoid(curve, x=fractions, axis=-1)
                    faith[branch][name] = dict(Del_zero=float(deletion), Ins_zero=float(insertion),
                                              OA_zero=float(insertion-deletion), curves=curve.tolist())
            dump(paths.study / "processing" / f"{image_id}.json", dict(row, metrics=metrics, in_processing_panel=panel is None or image_id in panel,
                 weights=weights, seconds=seconds, fusion_seconds=fusion_seconds, debug=debug,
                 faith=faith))
            if row in selected:
                records = randomize(R, model, x, image_id, d, maps)
                for record in records:
                    dump(paths.study / "sanity" / f"{image_id}__{record['stage']}.json", record)
                model.load_state_dict(torch.load(paths.checkpoint, map_location="cpu", weights_only=True))
                model.eval()


def main():
    cli = parser(__doc__)
    cli.add_argument("mode", choices=("localization", "processing"))
    cli.add_argument("--processing-panel", type=Path,
                     help="JSON array of archived processing-panel image IDs")
    args = cli.parse_args()
    paths = Paths(args)
    rows = json.loads((paths.paper / "manifest.json").read_text())
    R = runtime()
    if args.mode == "localization":
        localization(R, paths, rows)
    else:
        panel = json.loads(args.processing_panel.read_text()) if args.processing_panel else None
        processing(R, paths, rows, panel)


if __name__ == "__main__":
    main()
