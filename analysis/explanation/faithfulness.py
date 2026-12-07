"""Reproduce Table 7 and Figure 10 perturbation scores (Sections 6.3 and 7.3.3)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import time

import numpy as np
from scripts import ccem_reviewer_checks as audit

from analysis.explanation.metrics import Localization, SEED, image_rng
from analysis.explanation.prepare import PAPER, build_model, fusion, runtime
from analysis.paths import Paths, dump, parser

FRACTIONS = np.linspace(0, 1, 21)
SINGLES = ["GradCAM++", "Ada-SISE", "IG_Smooth"]
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)

PROXY = (0.01, 0.02, 0.05, 0.10, 0.20)
GRID = [(i / 6, j / 6, (6 - i - j) / 6) for i in range(7) for j in range(7 - i)]
FINAL = tuple(np.linspace(0, 1, 11))


def normalized(rgb):
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


def telea(cv2, rgb, fov):
    # Verbatim S tiled_telea protocol: one fixed background, independent of ranking.
    rows, cols = np.indices(fov.shape) // 24
    result = rgb.copy()
    for parity in range(4):
        mask = fov & (((rows % 2) * 2 + cols % 2) == parity)
        result[mask] = cv2.inpaint(rgb, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)[mask]
    return result


def finish(R, hm, rm):
    # Exact one-hot CCEM path, including initial robust scaling and empty fallback.
    raw = {m: hm for m in SINGLES}
    norm = {m: R.core.robust_normalize(hm) for m in SINGLES}
    weights = dict(zip(SINGLES, [1., 0., 0.]))
    rel = dict(zip(SINGLES, [1., 0., 0.]))
    return audit.to_eval_map(R, audit.fuse(R, norm, raw, rm, weights, rel, 1., 1.5))


def top_support(hm, count, image_id, domain=70):
    # Exact support cardinality; shared seeded ties, no model/label selection.
    count = min(hm.size, max(0, int(count)))
    out = np.zeros_like(hm)
    if count:
        ix = np.lexsort((image_rng(image_id, domain).random(hm.size), -hm.ravel()))[:count]
        vals = hm.ravel()[ix]
        # Keep zero ties as a very small positive value, preserving their tie group.
        out.ravel()[ix] = np.maximum(vals, np.float32(1e-7))
    return out


def density_match(R, hm, count, image_id):
    # Blur scale is set by support alone. Truncate only the final overshoot.
    if np.count_nonzero(hm) >= count:
        return top_support(hm, count, image_id), 0.
    best = hm
    chosen = 0.
    for sigma in (.5, 1., 1.5, 2., 3., 4., 6., 8., 12., 16., 24., 32.):
        best = R.cv2.GaussianBlur(hm, (0, 0), sigmaX=sigma)
        chosen = sigma
        if np.count_nonzero(best) >= count:
            break
    return top_support(best, count, image_id), chosen


def geometry(R, hm, fov):
    nonzero = hm > 0
    n, labels, stats, centers = R.cv2.connectedComponentsWithStats(nonzero.astype(np.uint8), connectivity=8)
    vals, counts = np.unique(hm, return_counts=True)
    tied = counts[counts > 1].sum()
    return dict(nonzero_frac=float(nonzero.mean()), nonzero_fov=float(nonzero[fov].mean()),
                n_components=n-1, mean_component_size=float(stats[1:, 4].mean()) if n > 1 else 0.,
                largest_component=int(stats[1:, 4].max()) if n > 1 else 0,
                tied_pixel_frac=float(tied / hm.size), zero_tie_frac=float((hm == 0).mean()),
                max_tie_frac=float((hm == hm.max()).mean()),
                duplicate_excess_frac=float(1-len(vals)/hm.size),
                effective_nonzero_1e8=float((hm > 1e-8).mean()))


def mapset(R, d, row):
    maps = dict(zip(SINGLES, d["singles"]))
    maps["Equal"] = fusion(R, d, PAPER, np.inf)
    maps["CCEM"] = fusion(R, d, PAPER, .25)
    target = np.count_nonzero(maps["Equal"])
    details = {}
    for m in SINGLES:
        maps[m+"_finish"] = finish(R, maps[m], d["rm"])
        for suffix in ("", "_finish"):
            key = m + suffix + "_density"
            maps[key], sigma = density_match(R, maps[m+suffix], target, row["image_id"])
            details[key] = dict(sigma=sigma, target_nonzero=int(target))
    shape = d["fov"].shape
    points = np.zeros(shape, np.float32)
    pixels = np.flatnonzero(d["fov"])
    chosen = image_rng(row["image_id"], 71).choice(pixels, size=min(64, len(pixels)), replace=False)
    points.ravel()[chosen] = 1
    blob = R.cv2.GaussianBlur(points, (0, 0), sigmaX=8.) * d["fov"]
    maps["RandomBlob_density"] = top_support(blob, target, row["image_id"])
    y, x = np.indices(shape, dtype=np.float32)
    center = np.exp(-((y-(shape[0]-1)/2)**2+(x-(shape[1]-1)/2)**2)/(2*80.**2)) * d["fov"]
    maps["Center_density"] = top_support(center, target, row["image_id"])
    maps["Uniform"] = d["fov"].astype(np.float32)
    maps["Random"] = image_rng(row["image_id"], 99).random(shape, dtype=np.float32)*d["fov"]
    assert len(maps) == 18
    for key, hm in maps.items():
        assert hm.shape == (600, 600) and np.isfinite(hm).all()
        if key.endswith("_density"):
            assert np.count_nonzero(hm) == target
    return maps, details


class Scorer11:
    """Reuse preservation normalization with bounded batched perturbations."""

    def __init__(self, R, model, x, baseline, batch, amp):
        self.R, self.model, self.x, self.batch = R, model, x, batch
        self.torch = R.torch
        self.background = baseline
        self.amp = amp
        self.passes = 0
        self.orig, self.base = self.raw_scores(self.torch.cat([x, baseline]))
        self.denom = abs(self.orig - self.base)
        self.direction = 1.0 if self.orig >= self.base else -1.0

    def raw_scores(self, xs):
        with self.torch.inference_mode(), self.torch.autocast(
            self.x.device.type, dtype=self.torch.bfloat16, enabled=self.amp and self.x.is_cuda
        ):
            self.passes += len(xs)
            return self.model(xs.contiguous(memory_format=self.torch.channels_last)).view(-1).float().cpu().numpy()

    def score_maps(self, maps, fractions, image_id):
        with self.torch.inference_mode(), self.torch.autocast(
            self.x.device.type, dtype=self.torch.bfloat16, enabled=self.amp and self.x.is_cuda
        ):
            return self._score_maps(maps, fractions, image_id)

    def _score_maps(self, maps, fractions, image_id):
        if self.denom <= audit.EPS:
            return np.full((len(maps), 2, len(fractions)), np.nan)
        n = maps[0].size
        ks = [int(round(f * n)) for f in fractions]
        scores = np.full((len(maps), 2, len(ks)), np.nan)
        pending, positions, all_positions, outputs = [], [], [], []

        def flush():
            if pending:
                xs = self.torch.cat(pending).contiguous(memory_format=self.torch.channels_last)
                outputs.append(self.model(xs).view(-1).float())
                all_positions.extend(positions)
                self.passes += len(xs)
                pending.clear()
                positions.clear()

        for j, hm in enumerate(maps):
            order = audit.random_tie_order(hm, image_rng(image_id, 1))
            rank = np.empty(n, dtype=np.int32)
            rank[order] = np.arange(n, dtype=np.int32)
            rank = self.torch.from_numpy(rank.reshape(hm.shape)).to(self.x.device)
            change = self.x - self.background
            for f, k in enumerate(ks):
                if k in (0, n):
                    scores[j, :, f] = (1, 0) if k == 0 else (0, 1)
                    continue
                delta = change * (rank < k)
                for mode, perturbed in enumerate((self.x - delta, self.background + delta)):
                    positions.append((j, mode, f))
                    pending.append(perturbed)
                    if len(pending) == self.batch:
                        flush()
        flush()
        if outputs:
            raw = self.torch.cat(outputs).cpu().numpy()
            values = np.clip(self.direction * (raw - self.base) / self.denom, 0, 1)
            scores[tuple(zip(*all_positions))] = values
        return scores


class Scorer21:
    def __init__(self, R, model, x, base, batch=4, amp=True):
        self.amp = amp
        self.R, self.model, self.x, self.base, self.batch = R, model, x, base, batch
        self.orig, self.bg = self.raw(R.torch.cat([x,base]))
        self.denom = abs(float(self.orig)-float(self.bg))
        self.direction = 1. if self.orig >= self.bg else -1.

    def raw(self, xs):
        t = self.R.torch
        with t.inference_mode(), t.autocast(self.x.device.type, dtype=t.bfloat16, enabled=self.amp and self.x.is_cuda):
            return self.model(xs.contiguous(memory_format=t.channels_last)).flatten().float().cpu().numpy()

    def curves(self, hm, im):
        t = self.R.torch
        if self.denom <= 1e-8:
            return np.full((2,21), np.nan), np.full((2,21),np.nan)
        order = audit.random_tie_order(hm, image_rng(im, 1))
        rank = np.empty(hm.size, np.int32)
        rank[order] = np.arange(hm.size, dtype=np.int32)
        rank = t.from_numpy(rank.reshape(hm.shape)).to(self.x.device)
        result = np.empty((2,21), np.float64)
        raw = np.empty((2,21),np.float64)
        result[:,0],result[:,-1] = [1.,0.],[0.,1.]
        raw[:,0],raw[:,-1] = [self.orig,self.bg],[self.bg,self.orig]
        pending, positions = [], []
        def flush():
            if pending:
                values = self.raw(t.cat(pending))
                for pos,value in zip(positions,values):
                    raw[pos] = value
                    result[pos] = np.clip(self.direction*(float(value)-float(self.bg))/self.denom,0,1)
                pending.clear()
                positions.clear()
        for i, f in enumerate(FRACTIONS[1:-1],1):
            delta = (self.x-self.base)*(rank < round(float(f)*hm.size))
            for mode,img in enumerate((self.x-delta,self.base+delta)):
                pending.append(img)
                positions.append((mode,i))
                if len(pending) >= self.batch:
                    flush()
        flush()
        return result,raw


def fresh_deletion(R, d, model, x):
    scorer = Scorer11(R, model, x, R.torch.zeros_like(x), 2, False)
    absolute, signed = [], []
    for hm in d["norm"]:
        hm = np.maximum(R.cv2.resize(hm, x.shape[-2:][::-1]), 0)
        if float(hm.max()) <= audit.EPS:
            absolute.append(0.0)
            signed.append(0.0)
            continue
        if scorer.denom <= audit.EPS:
            absolute.append(0.5)
            signed.append(0.5)
            continue
        order = audit.repo_order(hm)
        keep = np.ones(hm.size, dtype=bool)
        keep[order[:round(0.05 * hm.size)]] = False
        score = scorer.raw_scores(x * R.torch.from_numpy(keep.reshape(hm.shape)).to(x.device))[0]
        drop = (float(scorer.orig) - float(score)) / (float(scorer.denom) + audit.EPS)
        absolute.append(np.clip(abs(drop), 0, 1))
        signed.append(np.clip(scorer.direction * drop, 0, 1))
    return absolute, signed


def model_maps(R, d, model, x, is_paper, cached_details=None):
    if cached_details is None:
        absolute, signed = fresh_deletion(R, d, model, x)
    else:
        absolute = cached_details["fresh_F"]
        signed = cached_details["signed_F"]
    factors = d["factors"].copy()
    if not is_paper:
        factors[:, 0] = absolute
    signed_factors = factors.copy()
    signed_factors[:, 0] = signed
    maps = {
        "M0": fusion(R, d, PAPER, 0.25, factors=factors),
        "M1": fusion(R, d, PAPER, np.inf),
        "M2": d["sg"],
    }
    if is_paper:
        maps["M3"] = fusion(R, d, PAPER, 0.25, factors=signed_factors)
    return maps, factors, absolute, signed


def raw_controls(R, model, rows, paths, amp):
    device = str(next(model.parameters()).device)
    # Exact paper settings. Never infer pre-compact maps from compact caches.
    from explanation.explainer.gradcampp import CompactGradCAMPlusPlus
    from explanation.explainer.adasise import AdaSISE,select_adasise_target_layers
    from explanation.explainer.smoothig import IntegratedGradientsSmoothGradXAI
    for method in SINGLES:
        if method == 'GradCAM++':
            explainer = CompactGradCAMPlusPlus(model,use_cbam=True)
        elif method == 'Ada-SISE':
            explainer = AdaSISE(model,input_size=(600,600),target_layers=select_adasise_target_layers(model,mode='lesion'),
                gpu_batch=4,device=device,score_mode='raw',gradient_score_mode='raw',alpha=.3,
                mask_power=2.,max_mask_area_ratio=.20,min_mask_area_ratio=.0005,otsu_relax_factor=1.)
        else:
            explainer = IntegratedGradientsSmoothGradXAI(model,device=device,nt_samples=64,n_steps=80,
                stdevs=.10,nt_type='smoothgrad_sq',attribution_mode='abs',blur=True,blur_ksize=15,
                internal_batch_size=1,nt_batch_size=1,alpha=.3)
        try:
            for row in rows:
                im=row['image_id']
                with np.load(paths.paper / "inputs" / f"{im}.npz") as z:
                    d=dict(z)
                begin=time.monotonic()
                raw_seed=int(image_rng(im,80).integers(2**31))
                R.torch.manual_seed(raw_seed)
                np.random.seed(raw_seed)
                x=R.torch.from_numpy(d['x']).to(device)
                output=explainer.generate_heatmap(input_tensor=x,target_class=0)
                hm=audit.to_eval_map(R,output[0])
                finished=finish(R,hm,d['rm'])
                rgb=np.rint(np.clip(d['x'][0].transpose(1,2,0)*STD+MEAN,0,1)*255).astype(np.uint8)
                compact=R.mu.final_compact_xai_map(raw_heatmap=hm,image_rgb=rgb.astype(np.float32)/255,
                    keep_percentile=94.,gamma=2.5,blur_sigma=.6,use_lesion_prior=True,suppress_optic_disc=True)
                after=R.mu.final_compact_xai_map(raw_heatmap=finished,image_rgb=rgb.astype(np.float32)/255,
                    keep_percentile=94.,gamma=2.5,blur_sigma=.6,use_lesion_prior=True,suppress_optic_disc=True)
                maps={method+'_raw':hm,method+'_raw_finish':finished,
                    method+'_regenerated_compact':audit.to_eval_map(R,compact),
                    method+'_finish_before_compact':audit.to_eval_map(R,after)}
                original = d["singles"][SINGLES.index(method)]
                dump(paths.faith / "raw" / f"{im}__{method}.json",
                     dict(image_id=im, split=row["split"], method=method,
                          generation_seconds=time.monotonic()-begin,
                          regenerated_compact_max_abs_diff=float(np.max(np.abs(original-compact))),
                          geometry={m: geometry(R, hm, d["fov"]) for m, hm in maps.items()}))
                evaluate_maps(R, model, paths, row, d, maps, "raw", amp)
        finally:
            if hasattr(explainer,'remove_hook'):
                explainer.remove_hook()
            if hasattr(explainer,'cam_explainer'):
                explainer.cam_explainer.activations_and_grads.release()
                explainer.gradcam_fallback.activations_and_grads.release()
            del explainer
            model.zero_grad(set_to_none=True)
            if device.startswith("cuda"):
                R.torch.cuda.empty_cache()


def backgrounds(R, d):
    x = d["x"]
    rgb = np.rint(np.clip(x[0].transpose(1, 2, 0) * STD + MEAN, 0, 1) * 255).astype(np.uint8)
    return dict(zero=np.zeros_like(x),
                blur=R.cv2.GaussianBlur(x[0].transpose(1, 2, 0), (0, 0), 10).transpose(2, 0, 1)[None],
                inpaint=normalized(telea(R.cv2, rgb, d["fov"].astype(bool))))


def evaluate_maps(R, model, paths, row, d, maps, panel, amp, baselines=None):
    image_id = row["image_id"]
    x = R.torch.from_numpy(d["x"]).to(next(model.parameters()).device)
    for baseline, background in backgrounds(R, d).items():
        if baselines is not None and baseline not in baselines:
            continue
        base = R.torch.from_numpy(background).to(x.device)
        if panel in {"main", "diagnostic_curves"}:
            scorer = Scorer11(R, model, x, base, 4, amp)
            curves = scorer.score_maps(list(maps.values()), FINAL, image_id)
            records = zip(maps, curves, [None] * len(maps))
            fractions = FINAL
        else:
            scorer = Scorer21(R, model, x, base, amp=amp)
            records = ((name, *scorer.curves(hm, image_id)) for name, hm in maps.items())
            fractions = FRACTIONS
        for name, curve, raw_curve in records:
            deletion, insertion = np.trapezoid(curve, fractions, axis=1)
            dump(paths.faith / panel / image_id / f"{name}__{baseline}.json",
                 dict(image_id=image_id, split=row["split"], method=name, baseline=baseline,
                      Del=float(deletion), Ins=float(insertion), OA=float(insertion-deletion),
                      curves=curve.tolist(), raw_curves=None if raw_curve is None else raw_curve.tolist(),
                      original=float(scorer.orig)))


def diagnostic(R, model, paths, row, d, amp):
    image_id = row["image_id"]
    x = R.torch.from_numpy(d["x"]).to(next(model.parameters()).device)
    blur = R.torch.from_numpy(backgrounds(R, d)["blur"]).to(x.device)
    scorer = Scorer11(R, model, x, blur, 4, amp)
    maps, factors, absolute, signed = model_maps(R, d, model, x, True)
    grid = [fusion(R, d, PAPER, .25, factors=factors, weights=w) for w in GRID]
    curves = scorer.score_maps(grid, PROXY, image_id)
    objective = (curves[:, 1, :] - curves[:, 0, :]).mean(axis=1)
    winner = int(np.nanargmax(objective)) if np.isfinite(objective).any() else GRID.index((1/3, 1/3, 1/3))
    maps["M5"] = grid[winner]
    loc = Localization(R, d["mask"], d["fov"])
    dump(paths.faith / "diagnostic" / f"{image_id}.json",
         dict(weights=GRID[winner], objective=float(objective[winner]),
              absolute=absolute, signed=signed, localization={m: loc.metrics(h) for m, h in maps.items()}))
    evaluate_maps(R, model, paths, row, d, maps, "diagnostic_curves", amp, ("zero", "blur"))


def main():
    from analysis.explanation.study import paper_maps

    cli = parser(__doc__)
    cli.add_argument("--phase", choices=("main", "matched", "raw", "diagnostic", "both"), default="both")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--fp32", action="store_true")
    args = cli.parse_args()
    paths = Paths(args)
    rows = json.loads((paths.paper / "manifest.json").read_text())
    assert len(rows) == 193 and sum(row["split"] == "test" for row in rows) == 60
    rows = sorted(rows, key=lambda row: row["split"] != "test")[:args.limit]
    R = runtime()
    R.torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = build_model(R, paths.checkpoint)
    amp = not args.fp32
    if args.phase == "raw":
        raw_controls(R, model, rows, paths, amp)
        return
    for row in rows:
        image_id = row["image_id"]
        with np.load(paths.paper / "inputs" / f"{image_id}.npz") as arrays:
            d = dict(arrays)
        if args.phase in {"main", "both"}:
            evaluate_maps(R, model, paths, row, d, paper_maps(R, d), "main", amp)
        if args.phase in {"matched", "both"}:
            maps, details = mapset(R, d, row)
            dump(paths.faith / "geometry" / f"{image_id}.json",
                 dict(row, details=details, geometry={m: geometry(R, h, d["fov"]) for m, h in maps.items()}))
            evaluate_maps(R, model, paths, row, d, maps, "matched", amp)
        if args.phase == "diagnostic":
            diagnostic(R, model, paths, row, d, amp)


if __name__ == "__main__":
    main()
