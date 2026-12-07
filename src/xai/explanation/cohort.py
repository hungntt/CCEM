import csv
from pathlib import Path

REFERENCES = Path(__file__).resolve().parents[3] / "ProjectDR2026/xai_result/ccem_input"


def lesion_ids():
    with (REFERENCES/"CCEM_Evaluation_Results/ccem_metrics_details.csv").open() as table:
        ids = sorted(row["Image_ID"] for row in csv.DictReader(table))
    if len(ids) != 193 or len(set(ids)) != 193:
        raise ValueError("Expected 193 unique image IDs in the paper CCEM evaluation")
    return ids
