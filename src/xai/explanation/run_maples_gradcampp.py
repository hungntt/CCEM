import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # src/xai/explanation
XAI_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))          # src/xai
SRC_DIR = os.path.abspath(os.path.join(XAI_DIR, ".."))              # src
TRAINING_DIR = os.path.join(SRC_DIR, "training")
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))        # repo root

for _p in (XAI_DIR, TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from augmentation import get_valid_transforms
from model import APTOSModel
from preprocessing import apply_clahe

from explanation.explainer.gradcampp import CompactGradCAMPlusPlus

from explanation.maple_utils import (
    calculate_localization_metrics,
    collect_maples_base_names,
    crop_image_and_mask,
    final_compact_xai_map,
    get_exact_image_path,
    get_true_labels_dict,
    load_maples_master_mask,
    load_state_dict_safely,
    make_compact_sample_figure,
    predict_grade,
    print_error_and_exit,
    print_step,
    print_success,
    print_warning,
)


@dataclass
class MaplesGradCamPPConfig:
    project_root: str
    model_version: str
    weight_path: str
    use_cbam: bool = False

    max_samples: int = 10
    img_size: int = 600

    keep_percentile: float = 94.0
    gamma: float = 2.5
    blur_sigma: float = 0.6
    alpha: float = 0.30

    messidor_img_dir: str | None = None
    maples_dir: str | None = None
    output_dir: str | None = None

    run_version: str = datetime.now().strftime("%Y%m%d_%H%M")


def create_overlay(image_rgb, heatmap, alpha=0.30, min_visible=1e-6):
    """
    Creates a transparent heatmap overlay matching the visualization style.
    """
    if image_rgb.max() <= 1.0:
        image_rgb = (image_rgb * 255).astype(np.uint8)
    else:
        image_rgb = image_rgb.astype(np.uint8)

    h, w = image_rgb.shape[:2]
    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    support = heatmap > min_visible
    overlay = image_rgb.astype(np.float32).copy()

    overlay[support] = (
        (1.0 - alpha) * image_rgb.astype(np.float32)[support]
        + alpha * heatmap_color.astype(np.float32)[support]
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


def run_maples_gradcampp_sample(config: MaplesGradCamPPConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lesion_types = [
        "Microaneurysms",
        "Hemorrhages",
        "Exudates",
        "CottonWoolSpots",
    ]

    if config.messidor_img_dir is None:
        config.messidor_img_dir = os.path.join(config.project_root, "datasets1")

    if config.maples_dir is None:
        config.maples_dir = os.path.join(config.project_root, "MAPLES-DR")

    if config.output_dir is None:
        exp_name = f"GradCAMpp_Eff_{config.model_version.upper()}"
        exp_name += "_CBAM" if config.use_cbam else "_Base"
        exp_name += f"_{config.run_version}"

        config.output_dir = os.path.join(
            config.project_root,
            "scripts",
            "gradcampp_results",
            exp_name,
        )

    visuals_dir = os.path.join(config.output_dir, "visuals")
    npy_dir = os.path.join(config.output_dir, "npy")

    os.makedirs(visuals_dir, exist_ok=True)
    os.makedirs(npy_dir, exist_ok=True)

    print_step("GRAD-CAM++ MAPLES SAMPLE INITIALIZATION")
    print_success(f"Device: {device}")
    print_success(f"Output dir: {config.output_dir}")

    weight_dir = os.path.dirname(config.weight_path)
    threshold_path = os.path.join(weight_dir, "best_thresholds.npy")

    if not os.path.exists(config.weight_path):
        print_error_and_exit("Weights file not found.", config.weight_path)

    if not os.path.exists(threshold_path):
        print_error_and_exit("Thresholds file not found.", threshold_path)

    coef = np.load(threshold_path)
    print_success(f"Regression thresholds loaded: {coef}")

    valid_split_path = os.path.join(weight_dir, "messidor_valid_split.csv")
    valid_ids = None

    if os.path.exists(valid_split_path):
        df_valid = pd.read_csv(valid_split_path)
        valid_ids = set(df_valid["image_id"].astype(str))
        print_success(
            f"Found validation split. Restricting to {len(valid_ids)} validation images."
        )
    else:
        print_warning("Using the external test manifest.")

    model_name_timm = f"tf_efficientnet_{config.model_version.lower()}_ns"

    model = APTOSModel(
        model_name=model_name_timm,
        num_classes=1,
        use_cbam=config.use_cbam,
        pretrained=False,
    )

    model = load_state_dict_safely(
        model=model,
        weight_path=config.weight_path,
        device=device,
        use_cbam=config.use_cbam,
    )

    model = model.to(device=device, memory_format=torch.channels_last).eval()

    print_success(
        f"Model loaded: {model_name_timm} | CBAM: {config.use_cbam}"
    )

    # Initialize Core Explainer
    if config.use_cbam:
        # The CAM only needs the output gradient at CBAM.
        model.encoder.requires_grad_(False)
    explainer = CompactGradCAMPlusPlus(model=model, use_cbam=config.use_cbam)
    print_success(f"Target layer configured: {explainer.get_target_layer_name()}")

    transform = get_valid_transforms(config.img_size)

    from external import selected
    images = selected()
    base_names = list(images)
    valid_ids = None

    import json
    from dataclasses import asdict
    with open(os.path.join(config.output_dir, "config.json"), "w") as handle:
        json.dump({**asdict(config), "seed": 42, "device": device, "opencv": cv2.__version__}, handle, indent=2)
    torch.manual_seed(42)
    y_true_list = []
    y_pred_list = []
    rows = []

    metrics = {
        "Energy": [],
        "AUC": [],
        "IoU": [],
    }

    processed_count = 0
    fallback_counts = {}

    print_step(f"RUNNING COMPACT GRAD-CAM++ | max_samples={config.max_samples}")

    for base_name in base_names:
        if valid_ids is not None and base_name not in valid_ids:
            continue

        if processed_count >= config.max_samples:
            break

        compact_path = os.path.join(npy_dir, base_name + "_GradCAMpp_compact.npy")
        if os.path.isfile(compact_path):
            processed_count += 1
            continue

        original_img = cv2.imread(str(images[base_name]))

        if original_img is None:
            print_warning(f"Could not read image: {images[base_name]}")
            continue

        img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

        clean_img, _ = crop_image_and_mask(img_rgb, img_rgb)
        clean_img = apply_clahe(clean_img)

        clean_img_resized = cv2.resize(
            clean_img,
            (config.img_size, config.img_size),
            interpolation=cv2.INTER_LINEAR,
        )

        vis_img_float = np.float32(clean_img_resized) / 255.0

        input_tensor = transform(image=clean_img)["image"].unsqueeze(0).to(device)


        # Generate Raw Heatmap using Core Explainer
        # Targeting class 0 because of regression setup
        raw_heatmap, target_class = explainer.generate_heatmap(
            input_tensor=input_tensor,
            target_class=0
        )

        fallback_reason = getattr(explainer, "last_fallback_reason", "none")
        fallback_counts[fallback_reason] = fallback_counts.get(fallback_reason, 0) + 1

        # Apply shared post-processing pipeline
        heatmap = final_compact_xai_map(
            raw_heatmap=raw_heatmap,
            image_rgb=vis_img_float,
            keep_percentile=config.keep_percentile,
            gamma=config.gamma,
            blur_sigma=config.blur_sigma,
            use_lesion_prior=True,
            suppress_optic_disc=True,
        )

        # overlay = create_overlay(vis_img_float, heatmap, alpha=config.alpha)

        assert heatmap.shape == (600, 600) and np.isfinite(heatmap).all()
        temporary = compact_path + ".tmp.npy"
        np.save(temporary, heatmap)
        os.replace(temporary, compact_path)
        processed_count += 1
        print(f"{processed_count}/{len(base_names)} {base_name}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Compact Grad-CAM++ on MAPLES/MESSIDOR samples."
    )

    parser.add_argument("--model", type=str, default="B7")
    parser.add_argument("--weight_path", type=str, required=True)
    parser.add_argument("--use_cbam", action="store_true")

    parser.add_argument("--max_samples", type=int, default=10)
    parser.add_argument("--img_size", type=int, default=600)

    parser.add_argument("--keep_percentile", type=float, default=94.0)
    parser.add_argument("--gamma", type=float, default=2.5)
    parser.add_argument("--blur_sigma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=0.30)

    parser.add_argument("--messidor_img_dir", type=str, default=None)
    parser.add_argument("--maples_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    config = MaplesGradCamPPConfig(
        project_root=PROJECT_ROOT,
        model_version=args.model,
        weight_path=args.weight_path,
        use_cbam=args.use_cbam,
        max_samples=args.max_samples,
        img_size=args.img_size,
        keep_percentile=args.keep_percentile,
        gamma=args.gamma,
        blur_sigma=args.blur_sigma,
        alpha=args.alpha,
        messidor_img_dir=args.messidor_img_dir,
        maples_dir=args.maples_dir,
        output_dir=args.output_dir,
    )

    run_maples_gradcampp_sample(config)

    print("\nDone.")


if __name__ == "__main__":
    main()