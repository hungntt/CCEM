"""Tie-aware lesion localization for Table 6 and Figures 7, 9 and 10 (Section 6.2)."""

import zlib

import numpy as np
from scripts.ccem_reviewer_checks import EPS

SEED = 2027

def image_rng(image_id, domain):
    return np.random.default_rng([SEED, zlib.crc32(image_id.encode()), domain])


class Localization:
    def __init__(self, R, mask, fov):
        self.mask = mask
        self.selector = fov | mask
        self.y = mask[self.selector]
        self.dist = R.cv2.distanceTransform((~mask).astype(np.uint8), R.cv2.DIST_L2, 5)
        self.n_positive = int(self.y.sum())
        self.n_negative = self.y.size - self.n_positive
        self.k = max(1, int(round(mask.size * 0.01)))

    def precision(self, hm):
        flat = hm.ravel()
        threshold = np.partition(flat, flat.size - self.k)[flat.size - self.k]
        above = flat > threshold
        tied = flat == threshold
        labels = self.mask.ravel()
        return (np.count_nonzero(labels & above) +
                (self.k - np.count_nonzero(above)) *
                np.count_nonzero(labels & tied) / np.count_nonzero(tied)) / self.k

    def ranking(self, hm):
        # Compute sklearn-style average precision and tie-aware ROC AUC from
        # score groups. The zero plateau is a single group.
        if not self.n_positive or not self.n_negative:
            return np.nan, np.nan
        scores = hm[self.selector]
        positive_scores = scores > 0
        labels = self.y[positive_scores]
        scores = scores[positive_scores]
        order = np.argsort(scores)[::-1]
        sorted_scores = scores[order]
        ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True]) if order.size else order
        tp = np.r_[np.cumsum(labels[order])[ends], self.n_positive]
        count = np.r_[ends + 1, self.y.size]
        fp = count - tp
        ap = float(np.sum(np.diff(tp, prepend=0) * tp / count) / self.n_positive)
        auc = float(np.sum(np.diff(fp, prepend=0) * (tp + np.r_[0, tp[:-1]]))
                    / (2.0 * self.n_positive * self.n_negative))
        return ap, auc

    def metrics(self, hm):
        ap, auc = self.ranking(hm)
        top = hm == np.max(hm)
        # Averaging over tied maxima is the exact expectation of uniform
        # random tie-breaking, without Monte Carlo error.
        return dict(EBPG=float(np.sum(hm[self.mask], dtype=np.float64) /
                               (np.sum(hm, dtype=np.float64) + EPS)),
                    AUPRC=ap, AUROC=auc, P1=self.precision(hm),
                    PG=float(self.mask[top].mean()),
                    PG_tol15=float((self.dist[top] <= 15).mean()))


def with_lift(loc, heatmap):
    metrics = loc.metrics(heatmap)
    prevalence = loc.n_positive / loc.y.size
    return dict(metrics, Lift=metrics["AUPRC"] / prevalence if prevalence else np.nan,
                prevalence=prevalence)
