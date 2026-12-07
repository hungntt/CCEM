"""Prepare the locked MAPLES-DR inputs for Tables 6–7 and Figures 7–10."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import csv
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scripts import ccem_reviewer_checks as audit

from analysis.explanation.metrics import SEED
from analysis.paths import MAPLES_FLAGS, Paths, add_source_paths, dump, parser

PAPER = tuple(audit.PAPER_COEF.values())


def runtime():
    add_source_paths()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import cv2
    import torch
    from CCEM import ccem_core
    from explanation import maple_utils
    from training.augmentation import get_valid_transforms
    from training.model import APTOSModel
    from training.preprocessing import apply_clahe

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return SimpleNamespace(cv2=cv2, torch=torch, core=ccem_core, mu=maple_utils,
                           APTOSModel=APTOSModel, apply_clahe=apply_clahe,
                           get_valid_transforms=get_valid_transforms)


def build_model(R, checkpoint):
    torch = R.torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = audit.build_model(R, SimpleNamespace(model="B7", device="cpu", weight_path=checkpoint))
    return model.to(device=device, memory_format=torch.channels_last)


def save_inputs(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **arrays)
    temp.replace(path)


def maps_for(path, ids, allow_partial=False):
    index = set(audit.index_npy(path))
    by_name = {}
    for p in sorted(index):
        by_name.setdefault(Path(p).name, []).append(p)
    for image_id in ids:
        sources = []
        for suffix in ("GradCAMpp", "AdaSISE", "IGSG"):
            hits = by_name.get(f"{image_id}_{suffix}_compact.npy", [])
            if not hits and allow_partial:
                break
            if len(hits) != 1:
                raise ValueError(f"{image_id} {suffix}: {len(hits)} compact map matches")
            sources.append(hits[0])
        if len(sources) == 3:
            yield image_id, sources


def fusion(R, d, coefficients, tau, factors=None, weights=None):
    raw, norm = [dict(zip(audit.METHODS, d[key])) for key in ("raw", "norm")]
    if factors is None:
        factors = d["factors"]
    fac = {
        method: dict(zip(audit.FACTORS, map(float, row)))
        for method, row in zip(audit.METHODS, factors)
    }
    rel, default_weights = audit.weights_for(R, fac, dict(zip(audit.FACTORS, coefficients)), tau)
    selected = default_weights if weights is None else dict(zip(audit.METHODS, weights))
    return audit.to_eval_map(R, audit.fuse(R, norm, raw, d["rm"], selected, rel, 1.0, 1.5))


def main():
    cli = parser(__doc__, *MAPLES_FLAGS, "maps", "cohort", "factors")
    cli.add_argument("--regenerate", action="store_true", help="Generate compact maps and reliability factors")
    args = cli.parse_args()
    paths = Paths(args)
    R = runtime()
    with paths.cohort.open() as f:
        ids = [row["Image_ID"] for row in csv.DictReader(f)]
    assert len(set(ids)) == len(ids) == 193
    folders = {
        split: {p.stem for p in (paths.maples_masks / split).glob("*/*.png")}
        for split in ("train", "test")
    }
    index = audit.index_images(paths.maples_images)
    transform = R.get_valid_transforms(audit.IMG_SIZE)
    params = SimpleNamespace(maples_dir=paths.maples_masks, device="cpu")
    if args.regenerate:
        from analysis.explanation.study import compact_maps, generate

        model = build_model(R, paths.checkpoint)
        entries = ((image_id, None) for image_id in ids)
    else:
        with paths.factors.open() as f:
            cached = {r["Image_ID"]: r for r in csv.DictReader(f)}
        entries = maps_for(paths.maps, ids)
    manifest = []
    for image_id, sources in entries:
        splits = [s for s, members in folders.items() if image_id in members]
        if len(splits) != 1:
            raise ValueError(f"{image_id}: split ambiguity {splits}")
        img = audit.prepare_image(R, params, image_id, index, transform)
        if args.regenerate:
            x = img.x.to(next(model.parameters()).device).contiguous(memory_format=R.torch.channels_last)
            raw_maps, _, _ = generate(R, model, x, image_id)
            maps = compact_maps(R, raw_maps, img.vis)
            raw, norm, rm, fac = audit.compute_factors(R, model, x, maps, img.retina)
        else:
            maps = {m: np.load(p).astype(np.float32) for m, p in zip(audit.METHODS, sources)}
            raw, norm, rm, fac = audit.compute_factors(R, None, None, maps, img.retina)
            for m in audit.METHODS:
                fac[m]["F"] = float(cached[image_id][f"{m}_F"])
        factors = np.array([[fac[m][f] for f in audit.FACTORS] for m in audit.METHODS])
        prior = R.mu.lesion_candidate_prior(img.vis, valid_mask=img.retina)
        save_inputs(paths.paper / "inputs" / f"{image_id}.npz",
                    raw=list(raw.values()), norm=list(norm.values()), rm=rm,
                    mask=img.mask.astype(bool), fov=img.fov.astype(bool), x=img.x.numpy(),
                    sg=audit.to_eval_map(R, maps["IG_Smooth"]), prior=prior, factors=factors,
                    vis=img.vis, singles=[audit.to_eval_map(R, maps[m]) for m in audit.METHODS])
        manifest.append(dict(image_id=image_id, split=splits[0], image=index[image_id]))
    dump(paths.paper / "manifest.json", manifest)
    dump(paths.paper / "config.json", dict(seed=SEED, regenerated=args.regenerate,
         coefficients=PAPER, temperature=.25, blur=1, gamma=1.5))


if __name__ == "__main__":
    main()
