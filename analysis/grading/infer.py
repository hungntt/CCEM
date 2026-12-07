"""Run frozen grading for Tables 4–5 and Figures 4–6 (Sections 7.1–7.2)."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import os
import time
from pathlib import Path

from analysis.grading.cohort import BASELINE_CONFUSION, aptos, crop_slices, load_rgb, maples, messidor2
from analysis.paths import APTOS_FLAGS, MAPLES_FLAGS, MESSIDOR_FLAGS, Paths, add_source_paths, parser


class FundusDataset:
    def __init__(self, paths, transform, source_crop):
        self.paths = paths
        self.transform = transform
        self.source_crop = source_crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from training.preprocessing import apply_clahe, crop_image_from_gray

        image = load_rgb(self.paths[index])
        cropped = crop_image_from_gray(image) if self.source_crop else image[crop_slices(image)]
        return self.transform(image=apply_clahe(cropped))["image"]


def external(root, cohort):
    import pandas as pd

    frame = pd.read_csv(root / "test_gradable.csv").rename(columns={"image_id": "id"})
    overlap = pd.read_csv(root / "overlap.csv")
    assert set(overlap.source) <= {"own_segmentation", "FGADR", "APTOS", "EyePACS"}
    assert overlap.query("split == 'test' and source != 'own_segmentation'").empty
    assert len(frame) == {"ddr": 3759, "idrid": 103}[cohort]
    assert frame.id.is_unique and frame.path.is_unique
    assert frame.grade.isin(range(5)).all() and frame.split.eq("test").all()
    frame["path"] = frame.path.map(lambda path: str(root / path))
    assert all(Path(path).is_file() for path in frame.path)
    return frame


def main():
    cli = parser(__doc__, *MAPLES_FLAGS, *MESSIDOR_FLAGS, *APTOS_FLAGS, "ddr", "idrid")
    cli.add_argument("mode", choices=("baseline", "res768", "res896", "messidor2",
                                      "aptos", "maples", "messidor_tta", "tta", "adabn", "ddr", "idrid"))
    cli.add_argument("--batch-two", action="store_true", help="Use the matched-layout TTA comparison")
    args = cli.parse_args()
    add_source_paths()
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    run(args, Paths(args))


def run(args, paths):
    import cv2
    import numpy as np
    import timm
    import torch
    from sklearn.metrics import confusion_matrix
    from torch import nn
    from torch.utils.data import DataLoader
    from training.augmentation import get_valid_transforms
    from training.model import APTOSModel

    start = time.monotonic()
    locked = args.mode in {"maples", "messidor2", "ddr", "idrid"}
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"
    torch.set_num_threads(2 if use_cuda else 4)
    cv2.setNumThreads(1)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    thresholds = np.load(paths.thresholds)
    assert thresholds.shape == (4,) and np.all(np.diff(thresholds) > 0)
    if args.mode in {"ddr", "idrid"}:
        cohort = external(getattr(paths, args.mode), args.mode)
    elif args.mode == "aptos":
        cohort = aptos(paths)
    elif args.mode in {"messidor_tta", "messidor2"}:
        cohort = messidor2(paths).assign(split="test")
    else:
        cohort = maples(paths)
    size = {"res768": 768, "res896": 896}.get(args.mode, 600)
    singleton = locked or args.mode in {"baseline", "adabn", "res768", "res896"}
    singleton = singleton or (args.mode == "tta" and not args.batch_two)
    batch = 1 if singleton else 2
    if locked or args.mode in {"baseline", "res768", "res896"}:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    model = APTOSModel("tf_efficientnet_b7_ns", num_classes=1, use_cbam=True, pretrained=False)
    model.load_state_dict(torch.load(paths.checkpoint, map_location="cpu"))
    model = model.to(device).eval()
    if not singleton:
        model = model.to(memory_format=torch.channels_last)
    def loader(rows, size_batch=batch):
        images = FundusDataset(rows.path.tolist(), get_valid_transforms(size), args.mode == "aptos")
        return DataLoader(images, batch_size=size_batch)

    if args.mode == "adabn":
        bn_layers = [layer for layer in model.encoder.modules() if isinstance(layer, nn.BatchNorm2d)]
        assert bn_layers
        for layer in bn_layers:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
        train = cohort.loc[cohort.split == "train"]
        with torch.no_grad():
            for epoch in range(2):
                for inputs in loader(train.sample(frac=1, random_state=42+epoch), size_batch=2):
                    model(inputs.to(device))
        model.eval()
        cohort = cohort.loc[cohort.split == "test"].copy()

    views = {"single": (), "horizontal": (-1,), "vertical": (-2,)}
    if args.mode not in {"aptos", "tta", "messidor_tta"}:
        views = {"single": ()}
    results = {view: [] for view in views}
    with torch.inference_mode():
        for inputs in loader(cohort):
            inputs = inputs.to(device)
            if not singleton:
                inputs = inputs.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device, enabled=use_cuda and args.mode == "aptos"):
                for view, axis in views.items():
                    values = model(torch.flip(inputs, axis) if axis else inputs)
                    results[view].extend(values.flatten().float().cpu().tolist())
    for view, scores in results.items():
        cohort[view] = np.asarray(scores, dtype=np.float32) if locked else scores
    if len(views) == 3:
        cohort["tta"] = np.mean(cohort[list(views)].to_numpy(dtype="float32"), axis=1)
    pred = np.searchsorted(thresholds, cohort.single, side="right")
    matrix = confusion_matrix(cohort.grade, pred, labels=range(5))
    config = dict(torch=torch.__version__, opencv=cv2.__version__, timm=timm.__version__, mode=args.mode, seed=42, batch=batch, input_size=size, thresholds=thresholds.tolist(),
                  checkpoint=str(paths.checkpoint), fp16_autocast=use_cuda and args.mode=="aptos", device=device,
                  memory_layout="NCHW" if singleton else "channels_last",
                  views=list(views), matrix=matrix.tolist(), matches_maples_confusion=np.array_equal(matrix, BASELINE_CONFUSION),
                  precision="FP16 autocast" if use_cuda and args.mode == "aptos" else "FP32",
                  seconds=time.monotonic()-start)
    if args.mode == "adabn":
        config.update(adaptation_split="train", batch_norm_layers=len(bn_layers), passes=2,
                      running_stats="reset; cumulative batch averages", adaptation_shuffle_seeds=[42,43], adaptation_batch=2)
    output_mode = {"maples": "Paper_maples", "messidor2": "Paper_messidor",
                   "ddr": "Paper_ddr", "idrid": "Paper_idrid"}.get(args.mode, args.mode)
    target = paths.grading / output_mode
    target.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(target / "scores.csv", index=False, float_format="%.17g" if locked else None)
    (target / "config.json").write_text(json.dumps(config, indent=2))
    print(config, flush=True)



if __name__ == "__main__":
    main()
