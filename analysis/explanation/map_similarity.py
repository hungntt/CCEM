"""Windowed SSIM for parameter randomization (Sections 6.4 and 7.3.5)."""

import numpy as np
from scipy.ndimage import uniform_filter


def ssim(a, b, data_range=1.):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mean_a, mean_b = uniform_filter(a, 7), uniform_filter(b, 7)
    variance_a = (uniform_filter(a * a, 7) - mean_a * mean_a) * (49 / 48)
    variance_b = (uniform_filter(b * b, 7) - mean_b * mean_b) * (49 / 48)
    covariance = (uniform_filter(a * b, 7) - mean_a * mean_b) * (49 / 48)
    c1, c2 = (.01 * data_range)**2, (.03 * data_range)**2
    numerator = (2 * mean_a * mean_b + c1) * (2 * covariance + c2)
    denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (variance_a + variance_b + c2)
    return float((numerator / denominator)[3:-3, 3:-3].mean())
