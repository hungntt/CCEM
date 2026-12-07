#!/usr/bin/env python3
"""
CCEM reviewer checks: fusion ablations, sanity baselines, tie-robust faithfulness and
extra localization metrics for the ICMHI'27 CCEM paper (Table 9 follow-up).

Read-only with respect to the repo. It imports ccem_core / maple_utils / model code from
--repo, reads the saved compact explainer maps, the saved CCEM maps and
ccem_metrics_details.csv, and writes everything to --out
(default ~/ccem_reviewer_checks_YYYYmmdd_HHMMSS). Nothing inside the repo is modified.

What it computes, per image (resumable, one JSON line per image):
  R  reproduction   recomputed reliability factors / weights / CCEM map vs saved CSV + npy
                    (also settles the blur-sigma question: map max|diff| must be ~0)
  A  ablations      tau sweep incl. equal weight (tau = inf), leave-one-factor-out, F only,
                    CCEM_plain (same weights, no blur/robust-renorm/sharpen -> no plateau)
  B  matched finish each single explainer through CCEM's own final retina/blur/renorm/sharpen
  C  sanity maps    uniform-in-retina, random noise -> compact pipeline, lesion prior -> compact
  D  localization   EBPG, SoftPG, PG, PG@15px, TopK-PG 1%, P@1%, DistancePG (higher=better),
                    pixel AUROC / AUPRC in the field of view, max-tie pixels, nonzero fraction
  E  faithfulness   deletion / insertion / OA, repo tie order (reproduces the paper) and
                    random tie breaking (tie-robust)
  F  statistics     bootstrap 95% CIs, paired Wilcoxon + Holm, strata by correctness / grade

Typical use (run with the project's Python environment, from anywhere):
  python ccem_reviewer_checks.py --max_images 5 --faith none          # smoke test, ~1 min
  python ccem_reviewer_checks.py --faith none                         # all localization, ~10 min
  python ccem_reviewer_checks.py --faith core                         # + faithfulness, hours
  python ccem_reviewer_checks.py --faith core --out <existing dir>    # resume after a crash
  python ccem_reviewer_checks.py --report_only --out <existing dir>   # rebuild report only
"""
import argparse
import glob
import json
import math
import os
import platform
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# ----------------------------------------------------------------------------- constants
METHODS = ["GradCAM++", "Ada-SISE", "IG_Smooth"]
CSV_NAME = {"GradCAM++": "GradCAM++", "Ada-SISE": "Ada-SISE", "IG_Smooth": "IG_Smooth",
            "CCEM": "CCEM_Adaptive"}
KEYWORDS = {"GradCAM++": ["gradcam", "gcam"], "Ada-SISE": ["adasise", "ada-sise"],
            "IG_Smooth": ["smoothig", "smooth-ig", "igsg"]}
LESION_TYPES = ["Microaneurysms", "Hemorrhages", "Exudates", "CottonWoolSpots"]
FACTORS = ["F", "A", "C", "T", "P"]
PAPER_COEF = {"F": 0.35, "A": 0.20, "C": 0.20, "T": 0.15, "P": 0.10}
PAPER_TAU = 0.25
TAU_SWEEP = [0.05, 0.1, 0.5, 1.0, 2.0]
IMG_SIZE = 600
EPS = 1e-8

ORIGINALS = METHODS + ["CCEM"]
MF = ["MF_" + m for m in METHODS]
SANITY = ["Uniform_retina", "Random_compact", "Prior_compact"]
TAU_VARIANTS = ["tau_%g" % t for t in TAU_SWEEP]
LOFO = ["no_" + f for f in FACTORS] + ["only_F"]
ALL_VARIANTS = (ORIGINALS + ["CCEM_repro", "Equal", "CCEM_plain"] + TAU_VARIANTS + LOFO
                + MF + SANITY)
FAITH_SETS = {
    "none": [],
    "core": ORIGINALS + ["Equal", "no_F"] + MF + SANITY,
    "all": [v for v in ALL_VARIANTS if v != "CCEM_repro"],
}

LOC_METRICS = ["EBPG", "SoftPG", "PG", "PG_tol15", "TopKPG_1", "Precision_1", "DistancePG",
               "AUROC", "AUPRC"]
DESCRIPTIVE = ["MaxTiePixels", "NonzeroFrac", "BaseRate"]
FAITH_METRICS = ["Del_repo", "Ins_repo", "OA_repo", "Del_rand", "Ins_rand", "OA_rand"]
LOWER_IS_BETTER = {"Del_repo", "Del_rand"}
TEST_METRICS = LOC_METRICS + FAITH_METRICS


def log(msg):
    print("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


# ----------------------------------------------------------------------------- repo import
def import_repo(repo):
    for p in (repo / "src" / "xai", repo / "src" / "training"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import cv2
    import torch
    import CCEM.ccem_core as core
    import explanation.maple_utils as mu
    from model import APTOSModel
    from augmentation import get_valid_transforms
    from preprocessing import apply_clahe
    cv2.setNumThreads(max(1, (os.cpu_count() or 2) // 2))
    return SimpleNamespace(cv2=cv2, torch=torch, core=core, mu=mu, APTOSModel=APTOSModel,
                           get_valid_transforms=get_valid_transforms, apply_clahe=apply_clahe)


def build_model(R, args):
    model = R.APTOSModel(model_name="tf_efficientnet_%s_ns" % args.model.lower(), num_classes=1,
                         use_cbam=True, pretrained=False)
    # Same loading as run_maples_ccem.py (plain load_state_dict, strict).
    model.load_state_dict(R.torch.load(args.weight_path, map_location=args.device))
    return model.to(args.device).eval()


# ----------------------------------------------------------------------------- file indexes
def index_images(img_dir):
    """Same priority as get_exact_image_path: os.walk order, then extension order."""
    exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    idx = {}
    for root, _, files in os.walk(img_dir):
        fs = set(files)
        for ext in exts:
            for f in files:
                if f.endswith(ext) and f in fs:
                    stem = f[: -len(ext)]
                    idx.setdefault(stem, os.path.join(root, f))
    return idx


def index_npy(xai_dir):
    return glob.glob(os.path.join(xai_dir, "**", "*.npy"), recursive=True)


def find_method_npy(npy_files, img_id, kws):
    """Same rule as run_maples_ccem.find_method_npy (first glob match). Returns (path, n_matches)."""
    hits = [f for f in npy_files if img_id in os.path.basename(f)
            and any(k in os.path.basename(f).lower() for k in kws)]
    return (hits[0] if hits else None), len(hits)


# ----------------------------------------------------------------------------- preprocessing
def prepare_image(R, args, img_id, img_index, transform):
    cv2, mu = R.cv2, R.mu
    path = img_index.get(img_id)
    if path is None:
        raise FileNotFoundError("image not found for %s" % img_id)
    bgr = cv2.imread(path)
    if bgr is None:
        raise IOError("unreadable image %s" % path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    master = mu.load_maples_master_mask(img_id, args.maples_dir, rgb.shape, LESION_TYPES)
    clean_img, clean_mask = mu.crop_image_and_mask(rgb, master)
    clean_img = R.apply_clahe(clean_img)
    resized = np.clip(cv2.resize(clean_img, (IMG_SIZE, IMG_SIZE)), 0, 255).astype(np.uint8)
    vis = np.float32(resized) / 255.0
    mask = (cv2.resize(clean_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 127
            ).astype(np.float32)
    retina = mu.get_fundus_mask(vis, erode_size=21)         # what CCEM uses
    fov = mu.get_fundus_mask(vis, erode_size=1)             # un-eroded field of view
    x = transform(image=clean_img)["image"].unsqueeze(0).to(args.device)
    return SimpleNamespace(vis=vis, mask=mask, retina=retina, fov=fov, x=x)


# ----------------------------------------------------------------------------- fusion
def compute_factors(R, model, x, maps, retina):
    """Exact copy of the reliability part of ccem_core.adaptive_reliability_ccem."""
    core, cv2 = R.core, R.cv2
    shape = core.ensure_2d_float_map(maps["IG_Smooth"]).shape[:2]
    raw = {k: core.resize_to_match(maps[k], shape) for k in METHODS}
    norm = {k: core.robust_normalize(v) for k, v in raw.items()}
    rm = (core.resize_to_match(retina, shape, interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
    fac = {}
    for k in METHODS:
        hm = norm[k]
        fac[k] = {
            "F": float(core.quick_deletion_reliability(model=model, image_tensor=x, heatmap=hm,
                                                       remove_percent=5.0)),
            "A": float(core.agreement_score(name=k, normalized_maps=norm)),
            "C": float(core.compactness_score(hm)),
            "T": float(core.retina_containment_score(heatmap=hm, retina_mask=rm)),
            "P": float(core.peak_dominance_score(hm)),
        }
    return raw, norm, rm, fac


def reliability(fac, coef):
    out = {}
    for k in METHODS:
        s = 0.0
        for f in FACTORS:  # same accumulation order as ccem_core
            s = s + coef[f] * fac[k][f]
        out[k] = float(s)
    return out


def weights_for(R, fac, coef, tau):
    rel = reliability(fac, coef)
    if tau is None or math.isinf(tau):
        return rel, {k: 1.0 / len(METHODS) for k in METHODS}
    return rel, R.core.softmax_dict(rel, temperature=tau)


def fuse(R, norm, raw, rm, w, rel, blur, gamma, finish=True):
    """Post-fusion steps of adaptive_reliability_ccem (incl. its empty-map fallback)."""
    core, cv2 = R.core, R.cv2
    shape = norm["IG_Smooth"].shape
    f = np.zeros(shape, dtype=np.float32)
    for k in METHODS:
        f += w[k] * norm[k]
    f = f * rm
    if not finish:
        return core.min_max_normalize(f)
    if blur is not None and blur > 0:
        f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), sigmaX=blur)
    f = core.robust_normalize(f)
    if gamma is not None and gamma > 1.0:
        f = core.robust_normalize(np.power(f, gamma))
    if float(np.max(f)) <= EPS or float(np.sum(f)) <= EPS:
        for name in sorted(rel, key=rel.get, reverse=True):
            cand = core.robust_normalize(raw[name])
            masked = core.robust_normalize(cand * rm)
            if float(np.max(masked)) > EPS:
                cand = masked
            if float(np.max(cand)) > EPS:
                return cand
    return f


def lofo_coef(drop):
    c = {f: (0.0 if f == drop else PAPER_COEF[f]) for f in FACTORS}
    s = sum(c.values())
    return {f: v / s for f, v in c.items()}


def build_variants(R, args, img, maps, saved_ccem, raw, norm, rm, fac, rng):
    mu = R.mu
    V, W = {}, {}
    for m in METHODS:
        V[m] = maps[m]
    V["CCEM"] = saved_ccem

    def fused(name, coef, tau, finish=True):
        rel, w = weights_for(R, fac, coef, tau)
        V[name] = fuse(R, norm, raw, rm, w, rel, args.blur_sigma, args.sharpen_gamma, finish)
        W[name] = w
        return rel, w

    fused("CCEM_repro", PAPER_COEF, PAPER_TAU)
    fused("Equal", PAPER_COEF, math.inf)
    fused("CCEM_plain", PAPER_COEF, PAPER_TAU, finish=False)
    for t in TAU_SWEEP:
        fused("tau_%g" % t, PAPER_COEF, t)
    for f in FACTORS:
        fused("no_" + f, lofo_coef(f), PAPER_TAU)
    fused("only_F", {f: (1.0 if f == "F" else 0.0) for f in FACTORS}, PAPER_TAU)
    rel_paper = reliability(fac, PAPER_COEF)
    for m in METHODS:
        onehot = {k: (1.0 if k == m else 0.0) for k in METHODS}
        V["MF_" + m] = fuse(R, norm, raw, rm, onehot, rel_paper, args.blur_sigma, args.sharpen_gamma)
    compact_kw = dict(keep_percentile=args.keep_percentile, gamma=args.compact_gamma,
                      blur_sigma=args.compact_blur, use_lesion_prior=True, suppress_optic_disc=True)
    V["Uniform_retina"] = img.retina.astype(np.float32).copy()
    noise = rng.random((IMG_SIZE, IMG_SIZE)).astype(np.float32)
    V["Random_compact"] = mu.final_compact_xai_map(raw_heatmap=noise, image_rgb=img.vis, **compact_kw)
    prior = mu.lesion_candidate_prior(img.vis, valid_mask=img.retina)
    V["Prior_compact"] = mu.final_compact_xai_map(raw_heatmap=prior, image_rgb=img.vis, **compact_kw)
    return V, W


# ----------------------------------------------------------------------------- metrics
def to_eval_map(R, hm):
    hm = R.core.ensure_2d_float_map(hm)
    if hm.shape != (IMG_SIZE, IMG_SIZE):  # run_maples_ccem resizes with INTER_CUBIC
        hm = R.cv2.resize(hm, (IMG_SIZE, IMG_SIZE), interpolation=R.cv2.INTER_CUBIC)
    return np.maximum(np.nan_to_num(hm, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)


def localization(R, hm, mask, fov, dist, sel, y_sel):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    mx = float(np.max(hm))
    if mx <= EPS:
        out.update({k: 0.0 for k in LOC_METRICS})
        out.update(AUROC=np.nan, AUPRC=np.nan, MaxTiePixels=0, NonzeroFrac=0.0)
        return out
    h = hm / (mx + EPS)
    out["EBPG"] = float(np.sum(h * mask) / (np.sum(h) + EPS))
    out["SoftPG"] = R.core.soft_pointing_game(hm, mask)
    iy, ix = np.unravel_index(int(np.argmax(h)), h.shape)
    out["PG"] = 1.0 if mask[iy, ix] > 0.5 else 0.0
    out["PG_tol15"] = 1.0 if dist[iy, ix] <= 15.0 else 0.0
    out["DistancePG"] = float(np.clip(np.exp(-dist[iy, ix] / 20.0), 0.0, 1.0))
    out["TopKPG_1"] = R.core.topk_pointing_game(hm, mask, top_percent=1.0)
    out["Precision_1"] = R.core.saliency_precision_at_k(hm, mask, top_percent=1.0)
    s = h[sel]
    if y_sel.min() == y_sel.max():
        out["AUROC"] = out["AUPRC"] = np.nan
    else:
        out["AUROC"] = float(roc_auc_score(y_sel, s))
        out["AUPRC"] = float(average_precision_score(y_sel, s))
    out["MaxTiePixels"] = int(np.sum(h >= (float(np.max(h)) - 1e-6)))
    out["NonzeroFrac"] = float(np.mean(h[fov > 0] > EPS))
    return out


class Scorer:
    """Batched deletion/insertion with the exact normalisation of calculate_advanced_metrics."""

    def __init__(self, R, model, x, n_steps, batch):
        self.R, self.model, self.x, self.batch = R, model, x, batch
        self.torch = R.torch
        self.fractions = np.linspace(0.0, 1.0, max(int(n_steps), 1) + 1)
        with self.torch.no_grad():
            self.orig = float(model(x).view(-1)[0].cpu().item())
            self.base = float(model(self.torch.zeros_like(x)).view(-1)[0].cpu().item())
        self.denom = abs(self.orig - self.base)
        self.direction = 1.0 if self.orig >= self.base else -1.0
        self.passes = 2

    def _scores(self, xs):
        outs = []
        with self.torch.no_grad():
            for i in range(0, xs.shape[0], self.batch):
                outs.append(self.model(xs[i:i + self.batch]).view(-1).float().cpu().numpy())
        self.passes += xs.shape[0]
        raw = np.concatenate(outs)
        return np.clip(self.direction * (raw - self.base) / self.denom, 0.0, 1.0)

    def curves(self, hm, order):
        torch = self.torch
        if self.denom <= EPS or float(np.max(hm)) <= EPS:
            return np.nan, np.nan, np.nan
        n = hm.size
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        rank_t = torch.from_numpy(rank.reshape(hm.shape)).to(self.x.device)
        ks = [int(round(float(f) * n)) for f in self.fractions]
        masks = torch.stack([(rank_t < k) for k in ks]).to(self.x.dtype).unsqueeze(1)  # S,1,H,W
        x = self.x
        dele = x * (1.0 - masks)            # baseline is zeros
        ins = x * masks
        s = self._scores(torch.cat([dele, ins], dim=0))
        S = len(ks)
        d, i = s[:S], s[S:]
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        d_auc = float(trap(d, self.fractions))
        i_auc = float(trap(i, self.fractions))
        return d_auc, i_auc, i_auc - d_auc


def repo_order(hm):
    hm = hm / (float(np.max(hm)) + EPS)
    return np.argsort(hm.reshape(-1))[::-1]


def random_tie_order(hm, rng):
    flat = (hm / (float(np.max(hm)) + EPS)).reshape(-1)
    return np.lexsort((rng.random(flat.size), -flat))


# ----------------------------------------------------------------------------- per image
def process_image(R, args, model, transform, row, img_index, npy_files, ccem_npy_dir):
    img_id = str(row["Image_ID"])
    seed = np.random.SeedSequence([args.seed, zlib.crc32(img_id.encode())])
    rng_map, rng_tie = [np.random.default_rng(s) for s in seed.spawn(2)]
    rec = {"Image_ID": img_id, "True_Grade": int(row["True_Grade"]), "Pred_Grade": int(row["Pred_Grade"])}
    maps, checks = {}, {}
    for m in METHODS:
        p, n_hits = find_method_npy(npy_files, img_id, KEYWORDS[m])
        if p is None:
            raise FileNotFoundError("missing %s map for %s" % (m, img_id))
        maps[m] = np.load(p).astype(np.float32)
        checks["npy_matches_" + m] = n_hits
    saved_path = os.path.join(ccem_npy_dir, "%s_CCEM_Adaptive.npy" % img_id)
    saved = np.load(saved_path).astype(np.float32) if os.path.isfile(saved_path) else None

    img = prepare_image(R, args, img_id, img_index, transform)
    raw, norm, rm, fac = compute_factors(R, model, img.x, maps, img.retina)
    V, W = build_variants(R, args, img, maps, saved, raw, norm, rm, fac, rng_map)
    if saved is None:
        V["CCEM"] = V["CCEM_repro"]
        checks["saved_ccem_missing"] = 1

    # --- reproduction checks
    rel = reliability(fac, PAPER_COEF)
    for m in METHODS:
        c_rel, c_w = row.get("CCEM_Reliability_" + m), row.get("CCEM_Weight_" + m)
        if c_rel is not None and str(c_rel) != "nan":
            checks["rel_absdiff_" + m] = abs(rel[m] - float(c_rel))
        if c_w is not None and str(c_w) != "nan":
            checks["w_absdiff_" + m] = abs(W["CCEM_repro"][m] - float(c_w))
    if saved is not None:
        a = to_eval_map(R, saved)
        b = to_eval_map(R, V["CCEM_repro"])
        checks["ccem_map_maxabsdiff"] = float(np.max(np.abs(a - b)))

    # --- localization for every variant
    mask = img.mask
    dist = R.cv2.distanceTransform((1 - (mask > 0.5)).astype(np.uint8), R.cv2.DIST_L2, 5)
    sel = (img.fov > 0) | (mask > 0.5)
    y_sel = (mask[sel] > 0.5).astype(np.int32)
    base_rate = float(mask[sel].sum() / max(sel.sum(), 1))
    metrics = {}
    eval_maps = {}
    for name in ALL_VARIANTS:
        hm = to_eval_map(R, V[name])
        eval_maps[name] = hm
        metrics[name] = localization(R, hm, mask, img.fov, dist, sel, y_sel)
        metrics[name]["BaseRate"] = base_rate

    # --- faithfulness
    faith_set = FAITH_SETS[args.faith]
    if faith_set:
        scorer = Scorer(R, model, img.x, args.metric_steps, args.batch)
        for name in faith_set:
            hm = eval_maps[name]
            if "repo" in args.tie_modes:
                d, i, o = scorer.curves(hm, repo_order(hm)) if np.max(hm) > EPS else (np.nan,) * 3
                metrics[name].update(Del_repo=d, Ins_repo=i, OA_repo=o)
            if "random" in args.tie_modes:
                runs = [scorer.curves(hm, random_tie_order(hm, rng_tie)) for _ in range(args.tie_seeds)] \
                    if np.max(hm) > EPS else [(np.nan,) * 3]
                runs = np.array(runs, dtype=np.float64)
                metrics[name].update(Del_rand=float(np.mean(runs[:, 0])),
                                     Ins_rand=float(np.mean(runs[:, 1])),
                                     OA_rand=float(np.mean(runs[:, 2])))
        checks["forward_passes"] = scorer.passes
        # compare with the paper CSV (repo order)
        if "repo" in args.tie_modes:
            for m in ORIGINALS:
                for mine, theirs in [("Del_repo", "Deletion"), ("Ins_repo", "Insertion")]:
                    col = "%s_%s" % (CSV_NAME[m], theirs)
                    if col in row and str(row[col]) != "nan" and mine in metrics[m]:
                        checks["%s_absdiff_%s" % (mine, m)] = abs(metrics[m][mine] - float(row[col]))
    for m in ORIGINALS:
        for metric in ["EBPG", "SoftPG"]:
            col = "%s_%s" % (CSV_NAME[m], metric)
            if col in row and str(row[col]) != "nan":
                checks["%s_absdiff_%s" % (metric, m)] = abs(metrics[m][metric] - float(row[col]))

    if args.save_maps:
        d = os.path.join(args.out, "maps")
        os.makedirs(d, exist_ok=True)
        for name in args.save_maps:
            if name in V:
                np.save(os.path.join(d, "%s_%s.npy" % (img_id, name)), V[name].astype(np.float32))

    rec.update(factors=fac, reliability=rel,
               weights={k: W[k] for k in ["CCEM_repro", "Equal", "no_F"]},
               checks=checks, metrics=metrics)
    return rec


# ----------------------------------------------------------------------------- statistics
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m = int(ok.sum())
    running = 0.0
    for r, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out


def boot_ci(x, rng, B):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    means = x[rng.integers(0, x.size, size=(B, x.size))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if d.size < 5 or np.all(np.abs(d) < 1e-12):
        return 1.0 if d.size else np.nan
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return np.nan


def load_records(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def records_to_frame(recs):
    import pandas as pd
    rows = []
    for r in recs:
        for v, ms in r["metrics"].items():
            for k, val in ms.items():
                rows.append((r["Image_ID"], r["True_Grade"], r["Pred_Grade"], v, k,
                             np.nan if val is None else float(val)))
    return pd.DataFrame(rows, columns=["Image_ID", "True_Grade", "Pred_Grade", "Variant", "Metric", "Value"])


def wide(df, metric):
    return df[df.Metric == metric].pivot(index="Image_ID", columns="Variant", values="Value")


def best_of(df, candidates, metric):
    w = wide(df, metric)
    cands = [c for c in candidates if c in w.columns and w[c].notna().any()]
    if not cands:
        return None
    means = {c: w[c].mean() for c in cands}
    pick = min if metric in LOWER_IS_BETTER else max
    return pick(means, key=means.get)


def paired(df, ref, other_spec, metrics, rng, B):
    """other_spec: a variant name, or ('best', [candidates]) chosen per metric by mean."""
    rows = []
    for metric in metrics:
        w = wide(df, metric)
        other = best_of(df, other_spec[1], metric) if isinstance(other_spec, tuple) else other_spec
        if other is None or ref not in w.columns or other not in w.columns:
            continue
        d = (w[ref] - w[other]).to_numpy(dtype=float)
        d = d[~np.isnan(d)]
        if d.size == 0:
            continue
        mean, lo, hi = boot_ci(d, rng, B)
        better = (-d if metric in LOWER_IS_BETTER else d)
        rows.append(dict(metric=metric, ref=ref, other=other, n=int(d.size), diff=mean, ci_lo=lo,
                         ci_hi=hi, ref_better_frac=float(np.mean(better > 1e-12)),
                         ties_frac=float(np.mean(np.abs(d) <= 1e-12)), p=wilcoxon_p(d)))
    ps = holm([r["p"] for r in rows])
    for r, ph in zip(rows, ps):
        r["p_holm"] = float(ph)
    return rows


def summarise(args):
    import pandas as pd
    out = Path(args.out)
    recs = load_records(out / "per_image.jsonl")
    if not recs:
        raise SystemExit("no records in %s" % (out / "per_image.jsonl"))
    df = records_to_frame(recs)
    df.to_csv(out / "per_image_long.csv", index=False)
    rng = np.random.default_rng(args.seed)
    B = args.bootstrap
    variants = [v for v in ALL_VARIANTS if v in set(df.Variant)]
    metrics_present = [m for m in TEST_METRICS + DESCRIPTIVE if m in set(df.Metric)]
    faith_present = [m for m in FAITH_METRICS if m in set(df.Metric)]

    # ---- summary table
    srows = []
    for v in variants:
        for m in metrics_present:
            x = df[(df.Variant == v) & (df.Metric == m)].Value.to_numpy(dtype=float)
            if m in DESCRIPTIVE:
                xx = x[~np.isnan(x)]
                srows.append(dict(variant=v, metric=m, n=int(xx.size),
                                  mean=float(np.mean(xx)) if xx.size else np.nan,
                                  median=float(np.median(xx)) if xx.size else np.nan,
                                  ci_lo=np.nan, ci_hi=np.nan))
            else:
                mean, lo, hi = boot_ci(x, rng, B)
                srows.append(dict(variant=v, metric=m, n=int(np.sum(~np.isnan(x))), mean=mean,
                                  median=float(np.nanmedian(x)) if np.any(~np.isnan(x)) else np.nan,
                                  ci_lo=lo, ci_hi=hi))
    summary = pd.DataFrame(srows)
    summary.to_csv(out / "summary.csv", index=False)

    # ---- paired comparisons
    tm = [m for m in TEST_METRICS if m in set(df.Metric)]
    comps = [
        ("CCEM vs Equal (per-image weighting)", "CCEM", "Equal"),
        ("CCEM vs best original single (paper Table 9)", "CCEM", ("best", METHODS)),
        ("CCEM vs best matched-finish single", "CCEM", ("best", MF)),
        ("Equal vs best matched-finish single (fusion per se)", "Equal", ("best", MF)),
        ("CCEM vs no_F (deletion-factor circularity)", "CCEM", "no_F"),
        ("CCEM vs Prior_compact (prior-only sanity map)", "CCEM", "Prior_compact"),
        ("CCEM vs Random_compact (random explainer + post-processing)", "CCEM", "Random_compact"),
        ("CCEM vs CCEM_plain (final blur/renorm/sharpen)", "CCEM", "CCEM_plain"),
    ]
    prow = []
    for title, ref, other in comps:
        for r in paired(df, ref, other, tm, rng, B):
            r["comparison"] = title
            prow.append(r)
    ptab = pd.DataFrame(prow)
    ptab.to_csv(out / "paired_tests.csv", index=False)

    # ---- strata
    strat = []
    key_vars = [v for v in ["GradCAM++", "Ada-SISE", "IG_Smooth", "CCEM", "Equal", "Prior_compact"] if v in variants]
    key_metrics = [m for m in ["EBPG", "SoftPG", "AUPRC", "Del_rand", "OA_rand", "Del_repo", "OA_repo"]
                   if m in set(df.Metric)]
    groups = {
        "correct": df.True_Grade == df.Pred_Grade,
        "incorrect": df.True_Grade != df.Pred_Grade,
    }
    for g in sorted(df.True_Grade.unique()):
        groups["true_grade_%d" % g] = df.True_Grade == g
    for gname, gmask in groups.items():
        sub = df[gmask]
        n_img = sub.Image_ID.nunique()
        for v in key_vars:
            for m in key_metrics:
                x = sub[(sub.Variant == v) & (sub.Metric == m)].Value
                strat.append(dict(group=gname, n_images=n_img, variant=v, metric=m, mean=x.mean()))
    strat = pd.DataFrame(strat)
    strat.to_csv(out / "strata.csv", index=False)

    # ---- checks
    ck = pd.DataFrame([dict(Image_ID=r["Image_ID"], **r["checks"]) for r in recs])
    ck.to_csv(out / "checks.csv", index=False)

    # ---- weights
    wrows = []
    for r in recs:
        w = r["weights"]["CCEM_repro"]
        wrows.append(dict(Image_ID=r["Image_ID"], **{"w_" + k: v for k, v in w.items()},
                          **{"%s_%s" % (m, f): r["factors"][m][f] for m in METHODS for f in FACTORS}))
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(out / "weights_factors.csv", index=False)

    write_report(args, out, recs, summary, ptab, strat, ck, wdf, variants, faith_present)
    log("report written: %s" % (out / "report.md"))


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "NA"
    return ("%%.%df" % nd) % x


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def write_report(args, out, recs, summary, ptab, strat, ck, wdf, variants, faith_present):
    L = []
    cfg = json.loads((out / "run_config.json").read_text()) if (out / "run_config.json").exists() else {}
    L.append("# CCEM reviewer checks\n")
    L.append("Images: %d | faith: %s | tie modes: %s | generated %s | repo HEAD %s\n" % (
        len(recs), cfg.get("faith"), cfg.get("tie_modes"), datetime.now().strftime("%F %T"),
        cfg.get("repo_head", "?")))

    def S(v, m):
        r = summary[(summary.variant == v) & (summary.metric == m)]
        return None if r.empty else r.iloc[0]

    # ---------------- flags
    flags = []
    tol_map = 1e-4
    if "ccem_map_maxabsdiff" in ck:
        bad = int((ck.ccem_map_maxabsdiff > tol_map).sum())
        worst = float(ck.ccem_map_maxabsdiff.max())
        if bad:
            flags.append("REPRODUCTION FAILED for %d/%d images (worst map max|diff| = %.2e). The saved "
                         "CCEM maps were NOT produced by this code with blur=%.2f, gamma=%.2f, tau=%.2f. "
                         "Do not mix numbers from this report with Table 9 until resolved."
                         % (bad, len(ck), worst, args.blur_sigma, args.sharpen_gamma, PAPER_TAU))
        else:
            flags.append("OK: saved CCEM maps reproduced exactly (worst max|diff| = %.1e) with blur=%.2f, "
                         "gamma=%.2f, tau=%.2f." % (worst, args.blur_sigma, args.sharpen_gamma, PAPER_TAU))
    for col in [c for c in ck.columns if c.startswith("Del_repo_absdiff") or c.startswith("Ins_repo_absdiff")]:
        if ck[col].max() > 1e-3:
            flags.append("WARNING: %s up to %.4f vs ccem_metrics_details.csv (GPU nondeterminism is "
                         "~1e-5; larger means a different model/input/order)." % (col, ck[col].max()))
    if not ptab.empty:
        eq = ptab[ptab.comparison.str.startswith("CCEM vs Equal")]
        for m in ["SoftPG", "Del_rand", "OA_rand", "Del_repo", "OA_repo", "EBPG", "AUPRC"]:
            r = eq[eq.metric == m]
            if r.empty:
                continue
            r = r.iloc[0]
            sig = r.p_holm < 0.05
            good = (r["diff"] < 0) if m in LOWER_IS_BETTER else (r["diff"] > 0)
            flags.append("%s CCEM vs Equal on %s: diff %s [%s, %s], Holm p=%s -> %s" % (
                "OK:" if (sig and good) else "CLAIM AT RISK:", m, fmt(r["diff"]), fmt(r.ci_lo), fmt(r.ci_hi),
                fmt(r.p_holm, 4), "per-image weighting helps" if (sig and good)
                else "no evidence that per-image weighting beats equal weighting"))
    tie_c = S("CCEM", "MaxTiePixels")
    tie_i = S("IG_Smooth", "MaxTiePixels")
    if tie_c is not None and tie_i is not None:
        flags.append("SoftPG plateau: median pixels tied at the global max: CCEM %s vs IG_Smooth %s "
                     "(SoftPG = 1 whenever any tied pixel touches a lesion)." % (
                         fmt(tie_c["median"], 0), fmt(tie_i["median"], 0)))
    for v in ["Prior_compact", "Random_compact", "Uniform_retina"]:
        for m in ["EBPG", "SoftPG"]:
            sv = S(v, m)
            if sv is None:
                continue
            beaten = [s for s in METHODS if S(s, m) is not None and sv["mean"] > 0
                      and sv["mean"] >= S(s, m)["mean"]]
            if beaten:
                flags.append("SANITY: %s reaches %s %s, >= %s. Post-processing / lesion prior alone "
                             "explains part of the localization." % (v, m, fmt(sv["mean"]), ", ".join(beaten)))
    if "Del_repo" in faith_present and "Del_rand" in faith_present:
        for v in ["CCEM", "IG_Smooth", "Ada-SISE", "GradCAM++", "Equal"]:
            a, b = S(v, "Del_repo"), S(v, "Del_rand")
            if a is not None and b is not None and abs(a["mean"] - b["mean"]) > 0.02:
                flags.append("TIES: %s deletion changes %s -> %s when ties are broken randomly." % (
                    v, fmt(a["mean"]), fmt(b["mean"])))
    if not wdf.empty:
        wmax = wdf[["w_" + m for m in METHODS]].max(axis=1)
        flags.append("Weights: mean %s; range [%s, %s]; one explainer > 0.5 on %.1f%% of images "
                     "(paper: 0.30/0.32/0.38, 0.08-0.77, 28%%)." % (
                         "/".join(fmt(wdf["w_" + m].mean(), 2) for m in METHODS),
                         fmt(float(wdf[["w_" + m for m in METHODS]].min().min()), 2),
                         fmt(float(wmax.max()), 2), 100.0 * float((wmax > 0.5).mean())))
    L.append("## Flags (read first)\n")
    L += ["- " + f for f in flags]
    L.append("")

    # ---------------- main table
    def table(title, vs, ms):
        rows = []
        for v in vs:
            if v not in variants:
                continue
            row = [v]
            for m in ms:
                s = S(v, m)
                if s is None:
                    row.append("NA")
                elif m in DESCRIPTIVE:
                    row.append(fmt(s["median"], 0 if m == "MaxTiePixels" else 4))
                else:
                    scale = 100.0 if m in ("EBPG", "SoftPG", "Precision_1") else 1.0
                    nd = 2 if scale == 100.0 else 3
                    row.append("%s [%s, %s]" % (fmt(s["mean"] * scale, nd), fmt(s.ci_lo * scale, nd),
                                                fmt(s.ci_hi * scale, nd)))
            if all(c.startswith("NA") for c in row[1:]):
                continue
            rows.append(row)
        L.append("## " + title + "\n")
        L.append(md_table(["Variant"] + ms, rows))

    loc_main = ["EBPG", "SoftPG", "PG_tol15", "Precision_1", "AUROC", "AUPRC"]
    table("Main: originals, equal weight, matched finish, sanity (EBPG/SoftPG/P@1 in %)",
          ORIGINALS + ["Equal", "CCEM_plain"] + MF + SANITY, loc_main)
    if faith_present:
        table("Faithfulness (repo tie order reproduces Table 9; rand = random tie breaking)",
              FAITH_SETS["all"], faith_present)
    table("Tau sweep (tau=inf is Equal)", ["tau_0.05", "tau_0.1", "CCEM_repro", "tau_0.5", "tau_1", "tau_2", "Equal"],
          ["EBPG", "SoftPG", "AUPRC"] + [m for m in ["Del_rand", "OA_rand"] if m in faith_present])
    table("Leave-one-factor-out", ["CCEM_repro"] + LOFO,
          ["EBPG", "SoftPG", "AUPRC"] + [m for m in ["Del_rand", "OA_rand"] if m in faith_present])
    table("Descriptive (medians): ties at max, nonzero fraction, lesion base rate",
          ORIGINALS + ["Equal", "CCEM_plain"] + MF + SANITY, DESCRIPTIVE)
    L.append("Lesion base rate = lesion pixels / field-of-view pixels; EBPG of a uniform map equals it.\n")
    L.append("DistancePG = exp(-d/20) at the argmax: HIGHER is better (the repo report labels it with a down arrow).\n")

    # ---------------- paired tests
    if not ptab.empty:
        L.append("## Paired comparisons (diff = ref - other; bootstrap 95% CI; Wilcoxon, Holm within each comparison)\n")
        for title in ptab.comparison.unique():
            sub = ptab[ptab.comparison == title]
            L.append("### " + title + "\n")
            L.append(md_table(["metric", "other", "diff", "95% CI", "ref better", "ties", "p_holm"], [
                [r.metric, r.other, fmt(r.diff), "[%s, %s]" % (fmt(r.ci_lo), fmt(r.ci_hi)),
                 "%.1f%%" % (100 * r.ref_better_frac), "%.1f%%" % (100 * r.ties_frac), fmt(r.p_holm, 4)]
                for r in sub.itertuples()]))

    # ---------------- strata
    if not strat.empty:
        L.append("## Strata (means)\n")
        piv = strat.pivot_table(index=["group", "n_images", "variant"], columns="metric", values="mean").reset_index()
        cols = [c for c in piv.columns if c not in ("group", "n_images", "variant")]
        L.append(md_table(["group", "n", "variant"] + cols,
                          [[r[0], r[1], r[2]] + [fmt(x) for x in r[3:]] for r in piv.itertuples(index=False)]))

    # ---------------- checks
    L.append("## Reproduction checks (max over images)\n")
    rows = [[c, fmt(float(ck[c].max()), 6)] for c in ck.columns if c != "Image_ID" and ck[c].dtype.kind in "fi"]
    L.append(md_table(["check", "max"], rows))
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- main
def git_head(repo):
    try:
        p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return p.stdout.strip() + ("-dirty" if dirty else "") if p.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="~/Projects/USTH/ProjectDR2026")
    ap.add_argument("--xai_dir", default="xai_result/ccem_input", help="relative to --repo unless absolute")
    ap.add_argument("--csv", default=None, help="default: <xai_dir>/CCEM_Evaluation_Results/ccem_metrics_details.csv")
    ap.add_argument("--messidor_img_dir", default="datasets/messidor-2-combined")
    ap.add_argument("--maples_dir", default="datasets/MAPLES-DR")
    ap.add_argument("--weight_path", default="src/experiments/Stage2_Finetune_B7_CBAM/stage2_best_model.pth")
    ap.add_argument("--model", default="B7")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="output folder (existing folder = resume)")
    ap.add_argument("--faith", choices=list(FAITH_SETS), default="core")
    ap.add_argument("--tie_modes", default="repo,random")
    ap.add_argument("--tie_seeds", type=int, default=1)
    ap.add_argument("--metric_steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8, help="forward batch for deletion/insertion")
    ap.add_argument("--blur_sigma", type=float, default=1.0, help="CCEM final blur (run_maples_ccem CLI default)")
    ap.add_argument("--sharpen_gamma", type=float, default=1.5)
    ap.add_argument("--keep_percentile", type=float, default=94.0)
    ap.add_argument("--compact_gamma", type=float, default=2.5)
    ap.add_argument("--compact_blur", type=float, default=0.6)
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--save_maps", default="", help="comma list of variants to save as npy, e.g. Equal,MF_IG_Smooth")
    ap.add_argument("--report_only", action="store_true")
    a = ap.parse_args()
    a.repo = Path(os.path.expanduser(a.repo)).resolve()
    rel = lambda p: str(p if os.path.isabs(os.path.expanduser(p)) else a.repo / p)
    a.xai_dir = rel(a.xai_dir)
    a.messidor_img_dir = rel(a.messidor_img_dir)
    a.maples_dir = rel(a.maples_dir)
    a.weight_path = rel(a.weight_path)
    a.csv = rel(a.csv) if a.csv else os.path.join(a.xai_dir, "CCEM_Evaluation_Results", "ccem_metrics_details.csv")
    a.tie_modes = [t.strip() for t in a.tie_modes.split(",") if t.strip()]
    a.save_maps = [s.strip() for s in a.save_maps.split(",") if s.strip()]
    if a.out is None:
        a.out = str(Path.home() / ("ccem_reviewer_checks_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    a.out = str(Path(os.path.expanduser(a.out)).resolve())
    return a


def main():
    args = parse_args()
    out = Path(args.out)
    if args.report_only:
        summarise(args)
        return
    if str(out).startswith(str(args.repo) + os.sep):
        raise SystemExit("--out must be outside the repo (keeps the repo untouched).")
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    R = import_repo(args.repo)
    if args.device is None:
        args.device = "cuda" if R.torch.cuda.is_available() else "cpu"
    R.torch.backends.cudnn.benchmark = False

    rows = pd.read_csv(args.csv).to_dict("records")
    if args.max_images:
        rows = sorted(rows, key=lambda r: str(r["Image_ID"]))[: args.max_images]
    jsonl = out / "per_image.jsonl"
    done = {r["Image_ID"] for r in load_records(jsonl)} if jsonl.exists() else set()
    cfg = dict(vars(args), repo=str(args.repo), repo_head=git_head(args.repo), started=datetime.now().isoformat(),
               python=platform.python_version(), numpy=np.__version__, torch=R.torch.__version__,
               n_rows_csv=len(rows))
    cfg_path = out / "run_config.json"
    if cfg_path.exists() and done:
        old = json.loads(cfg_path.read_text())
        for k in ["faith", "tie_modes", "tie_seeds", "blur_sigma", "sharpen_gamma", "seed", "metric_steps"]:
            if old.get(k) != cfg.get(k):
                raise SystemExit("resume mismatch on %s: %s vs %s (use a new --out)" % (k, old.get(k), cfg.get(k)))
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2, default=str))

    log("repo %s (%s) | device %s | images %d (done %d) | faith=%s ties=%s x%d" % (
        args.repo, cfg["repo_head"], args.device, len(rows), len(done), args.faith, args.tie_modes, args.tie_seeds))
    n_faith = len(FAITH_SETS[args.faith])
    per_img = 2 + 9 + n_faith * 2 * (args.metric_steps + 1) * (
        ("repo" in args.tie_modes) + args.tie_seeds * ("random" in args.tie_modes))
    log("forward passes per image ~%d (total ~%d)" % (per_img, per_img * (len(rows) - len(done))))

    model = build_model(R, args)
    transform = R.get_valid_transforms(IMG_SIZE)
    img_index = index_images(args.messidor_img_dir)
    npy_files = index_npy(args.xai_dir)
    ccem_npy_dir = os.path.join(args.xai_dir, "CCEM_Evaluation_Results", "npy")
    log("indexed %d images, %d npy files" % (len(img_index), len(npy_files)))

    t0, n_new, failures = time.time(), 0, []
    todo = [r for r in rows if str(r["Image_ID"]) not in done]
    for i, row in enumerate(todo):
        try:
            rec = process_image(R, args, model, transform, row, img_index, npy_files, ccem_npy_dir)
        except Exception as e:  # keep going; failures are listed at the end
            failures.append((row["Image_ID"], "%s: %s" % (type(e).__name__, e)))
            log("FAILED %s: %s" % (row["Image_ID"], e))
            continue
        with open(jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        n_new += 1
        el = time.time() - t0
        log("%d/%d %s | %.1fs/img | ETA %.1f min | map diff %s" % (
            i + 1, len(todo), rec["Image_ID"], el / n_new, el / n_new * (len(todo) - i - 1) / 60.0,
            fmt(rec["checks"].get("ccem_map_maxabsdiff", float("nan")), 2)))
    if failures:
        (out / "failures.txt").write_text("\n".join("%s\t%s" % f for f in failures))
        log("%d image(s) failed, see failures.txt" % len(failures))
    summarise(args)


if __name__ == "__main__":
    main()
