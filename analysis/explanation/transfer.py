"""Run fixed-rule transfer on DDR and IDRiD (Sections 3.2 and 7.3.1)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import csv
from pathlib import Path

import numpy as np
from scripts import ccem_reviewer_checks as audit

from analysis.explanation.prepare import build_model, runtime
from analysis.explanation.study import METHODS, compact_maps, fusion_maps, generate, metric
from analysis.paths import Paths, dump, parser


def cohort(root, manifest, count, locked=False):
    """Read a CSV with image_id, image and mask columns, ordered by ID before sampling."""
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    assert len({row["image_id"] for row in rows}) == len(rows)
    if locked:
        assert len(rows) == count
    else:
        rows.sort(key=lambda row: row["image_id"])
        indices = np.random.default_rng(0).choice(len(rows), size=count, replace=False)
        rows = [rows[i] for i in indices]
    return [dict(row, image=root / row["image"], mask=root / row["mask"]) for row in rows]


def prepare_image(R, row, transform):
    cv2 = R.cv2
    bgr = cv2.imread(str(row["image"]))
    mask = cv2.imread(str(row["mask"]), cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None:
        raise ValueError(f"Cannot decode image and lesion mask for {row['image_id']}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mask.shape != rgb.shape[:2]:
        mask = cv2.resize(mask, rgb.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
    mask = (mask != 0).astype(np.uint8) * 255
    image, mask = R.mu.crop_image_and_mask(rgb, mask)
    image = R.apply_clahe(image)
    size = (audit.IMG_SIZE, audit.IMG_SIZE)
    vis = cv2.resize(image, size).astype(np.float32) / 255.
    return dict(vis=vis, rm=R.mu.get_fundus_mask(vis, erode_size=21),
                fov=R.mu.get_fundus_mask(vis, erode_size=1).astype(bool),
                mask=cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 127,
                x=transform(image=image)["image"].unsqueeze(0))


def main():
    cli = parser(__doc__, "ddr", "idrid")
    cli.add_argument("dataset", choices=("ddr", "idrid"))
    cli.add_argument("--manifest", type=Path, help="Lesion-annotated cohort CSV (default: DATASET/lesions.csv)")
    cli.add_argument("--locked-panel", action="store_true", help="Manifest already lists the sampled IDs in order")
    args = cli.parse_args()
    paths = Paths(args)
    root = getattr(paths, args.dataset)
    rows = cohort(root, args.manifest or root / "lesions.csv", {"ddr": 40, "idrid": 27}[args.dataset],
                  locked=args.locked_panel)
    R = runtime()
    model = build_model(R, paths.checkpoint)
    transform = R.get_valid_transforms(audit.IMG_SIZE)
    device = next(model.parameters()).device
    results = []
    for row in rows:
        image_id = row["image_id"]
        d = prepare_image(R, row, transform)
        x = d["x"].to(device).contiguous(memory_format=R.torch.channels_last)
        raw, _, _ = generate(R, model, x, image_id)
        singles = compact_maps(R, raw, d["vis"])
        maps, weights, _ = fusion_maps(R, model, x, singles, d)
        results.append(dict(image_id=image_id, weights=weights,
                            metrics={m: metric(R, hm, d["mask"], d["fov"]) for m, hm in maps.items()}))
    means = {m: {key: float(np.nanmean([r["metrics"][m][key] for r in results]))
                 for key in ("EBPG", "AUPRC", "AUROC", "P1", "PG", "PG_tol15")}
             for m in (*METHODS, "Equal", "CCEM")}
    dump(paths.out / "explanation/transfer" / f"{args.dataset}.json",
         dict(seed=0, n=len(results), summary=means, images=results))


if __name__ == "__main__":
    main()
