"""Reproduce the ICMHI 2027 DR grading and CCEM analyses.

Run modules with `python -m analysis.<group>.<module> --help` or run their
files directly. Set DRCCEM_DATA, DRCCEM_CHECKPOINT, DRCCEM_THRESHOLDS and
DRCCEM_OUT, or pass the corresponding CLI flags. Downstream steps read
their inputs from the same output root.

Grading sequence:
  grading.messidor2 prepare
  grading.infer MODE  (aptos, maples, baseline, res768, res896, messidor2)
  grading.mask_proxy
  grading.messidor2 metrics
  grading.analyze sensitivity
  grading.analyze figures
  stats.resolution

Explanation sequence:
  explanation.prepare
  explanation.study localization
  explanation.faithfulness
  stats.tests paired
  stats.tests reliability
  stats.tests detected
  explanation.summarize figures

The archived localization path takes the Image_ID cohort CSV, three compact
.npy maps per image and an Image_ID-indexed reliability CSV with <method>_F
columns. Use `prepare --regenerate` for new maps on the same cohort. The
processing diagnostic and Figure 8 accept the original panel IDs and case
boxes as inputs. DDR and IDRiD transfer take a lesion cohort CSV with
image_id, image and mask columns, using paths relative to the dataset root.
"""
