"""
Tests for package.encoding_utils.voxel_reliability and its helper functions
_check_consistent_repetitions and noise_estimation.

Run with: pytest test_encoding_utils.py -v
"""

import pytest

import numpy as np

from numpy.testing import assert_almost_equal
from scipy.stats import beta

from BayesCompare.encoding_utils import (
    voxel_reliability,
    _neg_loglik,
    sample_noise_values,
)


@pytest.fixture
def noise_and_total_var():
    """Single fixture; tests can parametrize sizes if needed."""
    np.random.seed(0)
    total_var = np.random.uniform(1.0, 2.0, size=50)
    noise_var = np.random.uniform(0.1, 0.9, size=50) * total_var
    return noise_var, total_var


@pytest.fixture
def small_x():
    return np.array([0.2, 0.5, 0.8])


def make_voxel_data(n_voxels, reps, reps_max, noise_var, rng, total_var=1.0):
    """
    voxel = per-stimulus signal (shared across reps) + independent noise.
    Returns array of shape (n_voxels, n_stim, reps_max), NaN-padded where
    a stimulus has fewer than reps_max repetitions.
    """
    n_stim = len(reps)
    signal_var = total_var - noise_var
    signal = rng.normal(0, np.sqrt(signal_var), size=(n_voxels, n_stim, 1))
    noise = rng.normal(0, np.sqrt(noise_var), size=(n_voxels, n_stim, reps_max))
    data = signal + noise

    # True where the repetition does not exist for that stimulus
    pad_mask = np.arange(reps_max)[None, :] >= np.asarray(reps)[:, None]
    data[:, pad_mask] = np.nan
    return data


## Tests for voxel_reliability


@pytest.mark.parametrize("noise_var", [0.1, 0.5, 0.9])
def test_recovers_noise_variance_constant_reps(noise_var):
    rng = np.random.default_rng(0)
    n_voxels, n_stim, n_reps = 50, 500, 4
    reps = np.full(n_stim, n_reps)
    data = make_voxel_data(n_voxels, reps, n_reps, noise_var, rng)
    assert not np.isnan(data).any()

    reliability, sigma_noise, sigma_tot = voxel_reliability(data, reps)

    # Averaging over voxels keeps the sampling error small
    assert sigma_noise.mean() == pytest.approx(noise_var, abs=0.03)
    assert sigma_tot.mean() == pytest.approx(1.0, abs=0.05)
    assert reliability.mean() == pytest.approx(1 - noise_var, abs=0.05)

    # Per-voxel sanity check (looser)
    np.testing.assert_allclose(sigma_noise, noise_var, rtol=0.2)


@pytest.mark.parametrize("noise_var", [0.2, 0.7])
def test_recovers_noise_variance_unequal_reps(noise_var):
    """Includes stimuli with a single repetition, which should not contribute."""
    rng = np.random.default_rng(1)
    n_voxels, n_stim, reps_max = 50, 800, 5
    reps = rng.integers(1, reps_max + 1, size=n_stim)  # 1 to 5 reps per stimulus
    assert len(set(reps)) > 1 and (reps == 1).any()
    data = make_voxel_data(n_voxels, reps, reps_max, noise_var, rng)
    assert np.isnan(data).any()

    reliability, sigma_noise, _ = voxel_reliability(data, reps)

    assert sigma_noise.mean() == pytest.approx(noise_var, abs=0.03)
    assert reliability.mean() == pytest.approx(1 - noise_var, abs=0.05)


def test_voxel_reliability_output_shapes():
    rng = np.random.default_rng(2)
    n_voxels, n_stim, n_reps = 50, 500, 4
    reps = np.full(n_stim, n_reps)
    noise_var = 0.5
    data = make_voxel_data(n_voxels, reps, n_reps, noise_var, rng)

    reliability, sigma_noise, sigma_tot = voxel_reliability(data, reps)

    assert reliability.shape == (n_voxels,)
    assert sigma_noise.shape == (n_voxels,)
    assert sigma_tot.shape == (n_voxels,)


def test_voxel_reliability_perfectly_reliable_voxel_has_reliability_near_one():
    # No variability should produce a reliability of 1 and a noise variance of 0
    rng = np.random.default_rng(3)
    n_voxels, n_stim, n_reps = 50, 500, 4
    reps = np.full(n_stim, n_reps)
    noise_var = 0.0
    data = make_voxel_data(n_voxels, reps, n_reps, noise_var, rng)

    reliability, sigma_noise, _ = voxel_reliability(data, reps)
    assert_almost_equal(sigma_noise[0], 0.0)
    assert_almost_equal(reliability[0], 1.0)


## Tests for neg_loglik


def test_neg_loglik_positive_a_matches_manual_computation(small_x):
    a = 2.0
    expected = -(len(small_x) * np.log(a) + (a - 1) * np.sum(np.log(small_x)))
    result = _neg_loglik(a, small_x)
    assert np.isclose(result, expected)


@pytest.mark.parametrize("a", [0.0, -1.0, -0.5])
def test_neg_loglik_non_positive_a_returns_inf(a, small_x):
    result = _neg_loglik(a, small_x)
    assert result == np.inf


## Tests for sample_noise_values


@pytest.mark.parametrize("n_vals", [1, 5, 10])
def test_sample_noise_values_mle_shape_and_bounds(noise_and_total_var, n_vals):
    noise_var, total_var = noise_and_total_var

    noise_vals = sample_noise_values(
        noise_var=noise_var,
        total_var=total_var,
        n_vals=n_vals,
        method="mle",
        return_params=False,
    )

    assert noise_vals.shape == (n_vals,)
    assert np.all(noise_vals > 0.0)
    assert np.all(noise_vals < 1.0)


def test_sample_noise_values_mle_returns_params(noise_and_total_var):
    noise_var, total_var = noise_and_total_var
    n_vals = 5

    noise_vals, a, b = sample_noise_values(
        noise_var=noise_var,
        total_var=total_var,
        n_vals=n_vals,
        method="mle",
        return_params=True,
    )

    assert noise_vals.shape == (n_vals,)
    assert a > 0
    assert np.isclose(b, 1.0)


@pytest.mark.parametrize(
    "a_fixed,b_fixed,n_vals",
    [
        (2.0, 3.0, 3),
        (1.5, 1.0, 5),
        (2.5, 1.5, 7),
    ],
)
def test_sample_noise_values_fixed_uses_given_parameters(
    noise_and_total_var, a_fixed, b_fixed, n_vals
):
    noise_var, total_var = noise_and_total_var

    noise_vals, a, b = sample_noise_values(
        noise_var=noise_var,
        total_var=total_var,
        n_vals=n_vals,
        method="fixed",
        a=a_fixed,
        b=b_fixed,
        return_params=True,
    )

    assert noise_vals.shape == (n_vals,)
    assert np.isclose(a, a_fixed)
    assert np.isclose(b, b_fixed)

    n_bins = 2 * n_vals
    y_vals = np.linspace(1 / n_bins, (n_bins - 1) / n_bins, n_vals)
    expected_noise_vals = beta.ppf(y_vals, a_fixed, b_fixed)

    assert np.allclose(noise_vals, expected_noise_vals)


@pytest.mark.parametrize(
    "a_val,b_val",
    [
        (None, 1.0),
        (1.0, None),
        (None, None),
    ],
)
def test_sample_noise_values_fixed_missing_params_raises_value_error(
    noise_and_total_var, a_val, b_val
):
    noise_var, total_var = noise_and_total_var

    with pytest.raises(ValueError):
        sample_noise_values(
            noise_var=noise_var,
            total_var=total_var,
            n_vals=5,
            method="fixed",
            a=a_val,
            b=b_val,
        )


@pytest.mark.parametrize("invalid_method", ["unknown", "other", "MLE "])
def test_sample_noise_values_invalid_method_raises_not_implemented_error(
    noise_and_total_var, invalid_method
):
    noise_var, total_var = noise_and_total_var

    # Any method except 'mle' and 'fixed' should raise an error
    with pytest.raises(NotImplementedError):
        sample_noise_values(
            noise_var=noise_var,
            total_var=total_var,
            n_vals=5,
            method=invalid_method,
        )
