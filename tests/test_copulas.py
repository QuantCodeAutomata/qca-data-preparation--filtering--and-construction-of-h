"""Test all copula functions in src/copulas.py."""

import sys

sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest
from scipy.stats import norm

from src.copulas import (
    falk_michel_test,
    fit_copula_mle,
    prob_integral_transform,
    tdc_gumbel,
    tdc_husler_reiss,
    tdc_joe,
)


# ---------------------------------------------------------------------------
# Theoretical TDC – Gumbel copula
# ---------------------------------------------------------------------------

def test_gumbel_tdc_formula():
    # θ=2  →  λ_U = 2 - 2^(1/θ) = 2 - 2^(0.5) = 2 - √2 ≈ 0.5858
    tdc = tdc_gumbel(2.0)
    assert abs(tdc - (2 - 2 ** 0.5)) < 1e-10


def test_gumbel_tdc_independence():
    # θ=1 (independence)  →  λ_U = 2 - 2^1 = 0
    assert tdc_gumbel(1.0) == 0.0


def test_gumbel_tdc_comonotonicity():
    # θ→∞ (comonotonicity)  →  λ_U → 1
    assert tdc_gumbel(1000.0) > 0.99


# ---------------------------------------------------------------------------
# Theoretical TDC – Joe copula
# ---------------------------------------------------------------------------

def test_joe_tdc_formula():
    # θ=2  →  λ_U = 2 - 2^(1/θ) = 2 - √2 ≈ 0.5858  (same formula as Gumbel)
    assert abs(tdc_joe(2.0) - (2 - 2 ** 0.5)) < 1e-10


# ---------------------------------------------------------------------------
# Theoretical TDC – Hüsler-Reiss copula
# ---------------------------------------------------------------------------

def test_husler_reiss_tdc_formula():
    # θ=1  →  λ_U = 2 - 2*Φ(1/θ) = 2 - 2*Φ(1) = 2 - 2*0.8413 ≈ 0.3174
    tdc = tdc_husler_reiss(1.0)
    assert abs(tdc - (2 - 2 * norm.cdf(1.0))) < 1e-10


def test_husler_reiss_tdc_independence():
    # θ→0  →  Φ(1/θ)→1  →  λ_U → 0
    assert tdc_husler_reiss(1e-5) < 0.01


# ---------------------------------------------------------------------------
# Probability Integral Transform
# ---------------------------------------------------------------------------

def test_prob_integral_transform_range():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    u = prob_integral_transform(x)
    assert all(u > 0) and all(u < 1)
    assert abs(u.mean() - 0.5) < 0.2


# ---------------------------------------------------------------------------
# Copula MLE – Gumbel
# ---------------------------------------------------------------------------

def test_fit_gumbel_correlated():
    # Perfectly correlated data  →  θ >> 1, TDC close to 1
    np.random.seed(42)
    u = np.random.uniform(0, 1, 100)
    result = fit_copula_mle(u, u, 'gumbel')
    assert result['theta'] > 10      # strong upper-tail dependence
    assert result['tdc'] > 0.9


def test_fit_gumbel_independent():
    # Independent data  →  θ near 1, TDC well below 0.5
    np.random.seed(42)
    u = np.random.uniform(0, 1, 100)
    v = np.random.uniform(0, 1, 100)
    result = fit_copula_mle(u, v, 'gumbel')
    assert result['theta'] < 2.0
    assert result['tdc'] < 0.5


# ---------------------------------------------------------------------------
# Falk-Michel test
# ---------------------------------------------------------------------------

def test_falk_michel_independent():
    # Independent uniform data  →  should not reject H0 (p_value > 0.01)
    np.random.seed(42)
    u = np.random.uniform(0, 1, 2735)
    v = np.random.uniform(0, 1, 2735)
    result = falk_michel_test(u, v, 0.90)
    assert result['p_value'] > 0.01
    assert result['m'] > 0


def test_falk_michel_m_observations():
    # With threshold q=0.90, joint exceedances both > 0.90 expected ≈ T*(0.10)^2
    np.random.seed(0)
    T = 2735
    u = np.random.uniform(0, 1, T)
    v = np.random.uniform(0, 1, T)
    result = falk_michel_test(u, v, 0.90)
    expected_m = T * 0.10 * 0.10    # ≈ 27 observations
    assert abs(result['m'] - expected_m) / expected_m < 1.0  # within 100% (random)
