"""Tests for src/lf_proxies.py."""

import sys

sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.lf_proxies import compute_cqs, compute_csa, compute_hlr


# ---------------------------------------------------------------------------
# CQS  –  Closing Quoted Spread
# ---------------------------------------------------------------------------

def test_cqs_formula():
    # ask=100.5, bid=99.5  →  CQS = 2*(ask-bid)/(ask+bid) = 2*1/200 = 0.01
    assert abs(compute_cqs(100.5, 99.5) - 0.01) < 1e-10


def test_cqs_crossed_quotes():
    # bid > ask  →  crossed market  →  return NaN
    result = compute_cqs(99.0, 100.0)   # ask=99, bid=100  →  spread < 0
    assert np.isnan(result)


# ---------------------------------------------------------------------------
# HLR  –  High-Low Range
# ---------------------------------------------------------------------------

def test_hlr_formula():
    # high=105, low=95  →  HLR = 2*(H-L)/(H+L) = 2*10/200 = 0.10
    assert abs(compute_hlr(105, 95) - 0.10) < 1e-10


def test_hlr_high_equals_low():
    # H == L  →  HLR = 0
    assert compute_hlr(100, 100) == 0.0


# ---------------------------------------------------------------------------
# CSA  –  Corwin-Schultz Spread Estimator
# ---------------------------------------------------------------------------

def test_csa_negative_floored():
    # CSA must never be negative after flooring; result >= 0
    result = compute_csa(100, 98, 101, 99, 101, 100)
    assert result >= 0.0


def test_csa_k_constant():
    # k = 3 - 2*sqrt(2) ≈ 0.17157287525380993
    k = 3 - 2 * np.sqrt(2)
    assert abs(k - 0.17157287525380993) < 1e-10


def test_csa_formula_steps():
    # Manual step-by-step verification of the Corwin-Schultz estimator.
    H_t, L_t = 105, 95          # day t
    H_t1, L_t1 = 108, 98        # day t+1
    Open_t1, Close_t = 101, 100

    k = 3 - 2 * np.sqrt(2)

    # Adjust day-t prices for the overnight return
    r = Open_t1 / Close_t
    H_adj = H_t * r
    L_adj = L_t * r

    # Beta: sum of squared log high-low ranges over two consecutive days
    beta = (np.log(H_adj / L_adj)) ** 2 + (np.log(H_t1 / L_t1)) ** 2

    # Gamma: squared log range over the two-day combined window
    two_high = max(H_adj, H_t1)
    two_low = min(L_adj, L_t1)
    gamma = (np.log(two_high / two_low)) ** 2

    # Alpha: intermediate spread level
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)

    # Raw CSA and floor at zero
    CSA_raw = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    CSA = max(CSA_raw, 0)

    result = compute_csa(H_t, L_t, H_t1, L_t1, Open_t1, Close_t)
    assert abs(result - CSA) < 1e-10
