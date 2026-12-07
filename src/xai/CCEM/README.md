## Consensus-Calibrated Explanation Map (CCEM)

`ccem_core.py` fuses Grad-CAM++, Ada-SISE and SmoothGrad-IG maps of the frozen grader. Default mode
`adaptive_reliability` computes five annotation-free cues per map (score change F, agreement A, compactness C,
retinal containment T, peak dominance P), combines them as `R = 0.35F + 0.20A + 0.20C + 0.15T + 0.10P`, and turns
them into per-image weights with a softmax at temperature 0.25. Expert lesion masks are used only for evaluation.

`simple_average` gives the matched equal-fusion control. The other modes are kept for ablation.

```text
src/xai/CCEM/
  ccem_core.py         Shared post-processing, reliability cues, fusion, metrics
  run_maples_ccem.py   Runner: fuse saved .npy maps, write metrics and visuals
```

```bash
python src/xai/CCEM/run_maples_ccem.py --xai_dir <maps_dir> --weight_path <checkpoint>.pth \
  --threshold_path <best_thresholds.npy> --model B7 --use_cbam --ccem_mode adaptive_reliability
```
