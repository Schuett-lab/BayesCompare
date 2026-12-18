import numpy as np

from itertools import groupby
from joblib import Parallel, delayed
from typing import Optional, Tuple

from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import beta


def _within_residuals(arr):
    """Deviation of each trial from its stimulus mean; padding -> 0. (c, n_stim, m_max)"""
    return np.nan_to_num(arr - np.nanmean(arr, axis=2, keepdims=True))


def voxel_reliability(arr, counts):
    """
    Calculate voxel reliability by estimating noise variance across repetitions
    of the same stimuli.

    Parameters
    ----------

    voxel_data: NDArray, shape (n_voxels, n_stim, reps_max)
        Array containing single-trial data, grouped by stimuli. The last
        dimension is NaN-padded when repeats are not equal across stimuli

    counts: NDArray, shape (n_stim,)
        How many times each stim appears

    Returns
    -------

    reliability: np.array, shape (n_voxels,)
        Reliability score for each voxel

    sigma_noise: np.array, shape (n_voxels,)
        Estimated noise variance for each voxel

    sigma_tot: np.array, shape (n_voxels,)
        Total estimated variance for each voxel

    """
    sum_of_reps = counts.sum() - len(counts)  # n_trials - n_stim
    residuals = _within_residuals(arr)
    sigma_noise = (residuals**2).sum(axis=(1, 2)) / sum_of_reps
    sigma_tot = np.nanvar(arr, axis=(1, 2), ddof=1)
    reliability = 1 - sigma_noise / sigma_tot
    return reliability, sigma_noise, sigma_tot


def _neg_loglik(a, x):
    if a <= 0:
        return np.inf
    return -(len(x) * np.log(a) + (a - 1) * np.sum(np.log(x)))


def sample_noise_values(
    noise_var: NDArray,
    total_var: NDArray,
    n_vals: int = 10,
    method: str = "mle",
    a: Optional[float] = None,
    b: Optional[float] = None,
    return_params: bool = False,
) -> Tuple[NDArray, float, float] | NDArray:
    """
    Obtain noise values to use on the analysis. A beta-distribution is q fitted
    to the participant's SNR and values are sampled from the inverse CDF in
    order to sample more densely where the noise distribution's likelihood is
    higher
    """
    noise_ratio = noise_var / total_var
    # Fix b=1 and estimate a via maximum likelihood estimation
    if method == "mle":
        optimizer = minimize(
            _neg_loglik, x0=np.array([1.0]), args=(noise_ratio,), bounds=[(1e-6, None)]
        )
        a = optimizer.x[0]
        b = 1.0
    elif method == "fixed":
        if a is None or b is None:
            raise ValueError(
                f"Method {method} requires parameters a and b to be specified"
            )
    else:
        raise NotImplementedError(f"Invalid method {method}")

    # Sample from the CDF and obtain the corresponding values in the X-axis
    n_bins = 2 * n_vals
    y_vals = np.linspace(1 / n_bins, (n_bins - 1) / n_bins, n_vals)
    noise_vals = beta.ppf(y_vals, a, b)

    if return_params:
        return noise_vals, a, b
    else:
        return noise_vals
