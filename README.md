# Cross-Protocol Analysis and Consensus-Calibrated Saliency Fusion for Diabetic Retinopathy Grading

Code for the ICMHI 2027 paper *Cross-Protocol Analysis and Consensus-Calibrated Saliency Fusion for Diabetic
Retinopathy Grading Under Label Shift and Attribution Disagreement*.

A frozen EfficientNet-B7 + CBAM grader outputs a continuous DR severity score. The repository provides:

- **Cross-protocol analysis** that reports score ranking, cutoff transfer and reference agreement separately. It
  traces the dominant external error to microaneurysm-only mild disease, replicates it on Messidor-2 under
  adjudicated ICDR labels, and shows that larger inputs separate these cases from DR-free eyes without retraining.
- **CCEM (Consensus-Calibrated Explanation Map)**, an annotation-free fusion of Grad-CAM++, Ada-SISE and SmoothGrad
  Integrated Gradients with per-image weights from score sensitivity, inter-method agreement and spatial cues.
- **Joint evaluation** of grading and explanation: expert lesion masks, perturbation faithfulness under three
  replacements, matched equal fusion, prior-only controls and parameter randomization.

## Datasets

Located under `datasets/` and not tracked in git:

| Dataset | Purpose |
| --- | --- |
| EyePACS 2015 | Stage 1 pre-training (31,613 train / 3,513 val) |
| APTOS 2019 | Stage 2 fine-tuning and cutoff selection (2,929 train / 733 val) |
| MAPLES-DR | External grading (198 images) and lesion masks (193-image localization cohort) |
| Messidor-2 | Reference-standard replication with adjudicated ICDR labels (1,534 images) |
| DDR, IDRiD | Fixed-rule CCEM transfer (40 and 27 lesion-annotated images) |

## Project Layout

```text
src/
  data/               Folds, label auditing, dataset checks
  training/           EfficientNet-B7 + CBAM regression grader, two-stage training, evaluation
  xai/
    explanation/      Grad-CAM++, Ada-SISE, SmoothGrad-IG explainers and MAPLES-DR runners
    CCEM/             Consensus-calibrated fusion and runner
analysis/
  paths.py            Dataset, checkpoint and output locations (env vars or CLI flags)
  grading/            Frozen inference, ICDR mask proxy, Messidor-2, cross-protocol metrics
  explanation/        Map generation, localization, faithfulness, randomization, DDR/IDRiD transfer
  stats/              Bootstrap intervals, Holm-corrected tests, resolution sensitivity
scripts/              CCEM reliability-cue checks and rerun helpers
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DRCCEM_DATA=datasets DRCCEM_CHECKPOINT=<stage2_best_model.pth> DRCCEM_THRESHOLDS=<best_thresholds.npy>
```

## Model Training

The grader crops the retinal field, applies CLAHE to LAB luminance and resizes to 600 × 600. It is trained with
Smooth L1 loss and AdamW (EyePACS, then APTOS), and four ordered cutoffs are fitted on APTOS validation by Nelder–Mead.

```bash
python src/training/train_stage1.py --model B7 --use_cbam --batch_size 32 --epochs 10
python src/training/train_stage2.py --model B7 --use_cbam --batch_size 16 --epochs 20 --pretrain_path <stage1_best.pth>
```

## Cross-Protocol Grading

```bash
python analysis/grading/infer.py baseline       # MAPLES-DR, 600 px, source cutoffs
python analysis/grading/infer.py messidor2      # Messidor-2 replication
python analysis/grading/infer.py res768         # resolution sensitivity (also res896)
python analysis/grading/mask_proxy.py           # ICDR-style reference from MAPLES masks
python analysis/grading/analyze.py              # Table 4, Figures 4-5, cutoff refit
python analysis/grading/messidor2.py            # Table 5
python analysis/stats/resolution.py             # Figure 6
```

## Explainability Pipeline

Each explainer targets the continuous score before ordinal thresholding. Paper settings: SmoothGrad-IG with 16 noise
samples, σ = 0.10 and 24 steps; Ada-SISE on encoder stages 1–3.

```bash
python src/xai/explanation/run_maples_gradcampp.py --model B7 --weight_path <checkpoint>.pth --use_cbam --img_size 600
python src/xai/explanation/run_maples_adasise.py   --model B7 --weight_path <checkpoint>.pth --use_cbam --target_layer_mode lesion
python src/xai/explanation/run_maples_smoothig.py  --model B7 --weight_path <checkpoint>.pth --use_cbam --nt_samples 16
```

## CCEM: Consensus-Calibrated Explanation Map

All maps share field masking, optic-disc suppression, a lesion-candidate prior, percentile normalization,
sparsification and connected-component filtering. CCEM then scores each map with five annotation-free cues and
fuses them with a temperature softmax:

```text
R_m     = 0.35 F_m + 0.20 A_m + 0.20 C_m + 0.15 T_m + 0.10 P_m
alpha_m = softmax(R_m / 0.25)
H       = (sum_m alpha_m * H_m) ⊙ M_retina
```

`F` score change after removing the top 5% of pixels, `A` Spearman agreement, `C` Hoyer compactness, `T` retinal
containment, `P` peak dominance. Matched equal fusion shares every step except the weights.

```bash
python src/xai/CCEM/run_maples_ccem.py --xai_dir <maps_dir> --weight_path <checkpoint>.pth \
  --threshold_path <best_thresholds.npy> --model B7 --use_cbam --ccem_mode adaptive_reliability
python analysis/explanation/study.py --help        # localization, controls, randomization (Table 6)
python analysis/explanation/faithfulness.py --help # zero / blur / TELEA perturbations (Table 7)
python analysis/explanation/transfer.py --help     # DDR and IDRiD transfer
python analysis/stats/tests.py --help              # bootstrap CIs and Holm families (Figures 7, 9)
```

## Evaluation Metrics

| Metric | Direction | Meaning |
| --- | --- | --- |
| QWK, Accuracy | Higher | Agreement with the reference grades |
| AUROC | Higher | Score ranking (R2+, any DR, MA-only R1 vs R0) |
| EBPG | Higher | Fraction of saliency energy inside the expert lesion mask |
| AUPRC | Higher | Lesion-pixel average precision (primary localization endpoint) |
| P@1%, PG | Higher | Lesion fraction of the top 1% pixels; hit rate of the saliency peak |
| OA | Higher | Insertion AUC − deletion AUC under zero, blur and TELEA inpainting |

## Results

**Grading.** APTOS validation QWK 0.935 (private leaderboard 0.920). On MAPLES-DR the score separates R2+ disease
with AUROC 0.948. Messidor-2: QWK 0.731, referable AUROC 0.955. Inputs of 768–896 px raise MAPLES-DR accuracy from
0.470 to 0.591 and MA-only R1 vs R0 AUROC from 0.674 to 0.811 without retraining.

**Explanation (pooled MAPLES-DR, 193 images).**

| Method | EBPG | AUPRC | AUROC | P@1% | PG | OA blur | OA inpaint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grad-CAM++ | 0.059 | 0.023 | 0.535 | 0.029 | 0.114 | 0.066 | −0.001 |
| Ada-SISE | 0.035 | 0.011 | 0.523 | 0.030 | 0.021 | 0.057 | 0.053 |
| SG-IG | 0.105 | 0.043 | 0.597 | 0.087 | 0.166 | 0.236 | −0.012 |
| Equal fusion | 0.084 | 0.044 | 0.662 | 0.076 | 0.134 | 0.341 | 0.277 |
| **CCEM** | 0.090 | **0.048** | **0.662** | 0.078 | 0.148 | **0.342** | 0.275 |

CCEM reaches the highest lesion-pixel AUPRC of all maps, improves AUPRC (+0.004, p_H = 0.008) and EBPG
(+0.006, p_H = 0.011) over matched equal fusion, and keeps the faithfulness of fusion under blur and inpainting.
