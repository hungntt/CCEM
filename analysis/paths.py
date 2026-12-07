"""Dataset locations, output layout and repository imports for paper analyses."""

import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]


def add_source_paths():
    for directory in (REPO, REPO / "src", REPO / "src/xai", REPO / "src/training"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))


def parser(description, *locations):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--data", type=Path, help="Dataset root (DRCCEM_DATA)")
    cli.add_argument("--checkpoint", type=Path, help="Grader checkpoint (DRCCEM_CHECKPOINT)")
    cli.add_argument("--thresholds", type=Path, help="Frozen cutoffs (DRCCEM_THRESHOLDS)")
    cli.add_argument("--out", type=Path, help="Output root (DRCCEM_OUT)")
    for location in locations:
        cli.add_argument("--" + location.replace("_", "-"), type=Path)
    return cli


class Paths:
    def __init__(self, args):
        def choose(name, fallback, env=None):
            value = getattr(args, name, None)
            return Path(value or (os.environ.get(env) if env else None) or fallback).expanduser().resolve()

        self.data = choose("data", "datasets", "DRCCEM_DATA")
        self.out = choose("out", "outputs", "DRCCEM_OUT")
        weights = REPO / "src/experiments/Stage2_Finetune_B7_CBAM"
        self.checkpoint = choose("checkpoint", weights / "stage2_best_model.pth", "DRCCEM_CHECKPOINT")
        self.thresholds = choose("thresholds", weights / "best_thresholds.npy", "DRCCEM_THRESHOLDS")
        maples = self.data / "MAPLES-DR"
        self.maples_masks = choose("maples_masks", maples)
        self.maples_grades = choose("maples_grades", maples)
        self.maples_images = choose("maples_images", self.data / "messidor-2-combined")
        self.messidor_images = choose("messidor_images", self.data / "messidor-2/IMAGES")
        self.messidor_pairs = choose("messidor_pairs", self.data / "messidor-2/messidor-2.csv")
        self.krause_labels = choose("krause_labels", self.data / "messidor-2/messidor_data.csv")
        self.aptos_images = choose("aptos_images", self.data / "APTOS/train_images")
        self.aptos_folds = choose("aptos_folds", self.data / "APTOS/train_folds.csv")
        self.ddr = choose("ddr", self.data / "DDR")
        self.idrid = choose("idrid", self.data / "IDRiD")
        self.maps = choose("maps", self.data / "ccem_input")
        self.cohort = choose("cohort", self.maps / "CCEM_Evaluation_Results/ccem_metrics_details.csv")
        self.factors = choose("factors", self.maps / "weights_factors.csv")
        self.grading = self.out / "grading"
        self.paper = self.out / "explanation/paper"
        self.study = self.out / "explanation/study"
        self.faith = self.out / "explanation/faithfulness"
        self.stats = self.out / "stats"
        self.figures = self.out / "figures"


MAPLES_FLAGS = ("maples_images", "maples_grades", "maples_masks")
MESSIDOR_FLAGS = ("messidor_images", "messidor_pairs", "krause_labels")
APTOS_FLAGS = ("aptos_images", "aptos_folds")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)
