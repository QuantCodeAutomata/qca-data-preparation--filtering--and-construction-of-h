"""Tests for src/hf_benchmarks.py."""

import sys

sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.hf_benchmarks import (
    aggregate_daily_vw,
    compute_bar_pes,
    compute_bar_ppi,
    compute_bar_pqs,
    compute_bar_prs,
    lee_ready_direction,
)


# ---------------------------------------------------------------------------
# PES  –  Effective Spread
# ---------------------------------------------------------------------------

def test_pes_formula():
    # P=100, M=99.5, D=+1  →  PES = 2*1*(ln(100)-ln(99.5)) = 2*ln(100/99.5) ≈ 0.01003
    assert abs(compute_bar_pes(100, 99.5, 1) - 2 * np.log(100 / 99.5)) < 1e-10


def test_pes_non_negative():
    # PES should always be non-negative regardless of trade direction.
    # D=+1, P>M  →  PES = 2*(+1)*(ln(P)-ln(M)) > 0
    pes = compute_bar_pes(101, 100, 1)
    assert pes > 0
    # D=-1, P<M  →  PES = 2*(-1)*(ln(P)-ln(M)) = 2*(-1)*(neg) > 0
    pes2 = compute_bar_pes(99, 100, -1)
    assert pes2 > 0


# ---------------------------------------------------------------------------
# PQS  –  Quoted Spread
# ---------------------------------------------------------------------------

def test_pqs_formula():
    # ask=100.5, bid=99.5  →  PQS = 2*(ask-bid)/(ask+bid) = 2*1/200 = 0.01
    assert abs(compute_bar_pqs(100.5, 99.5) - 0.01) < 1e-10


# ---------------------------------------------------------------------------
# PPI  –  Price Impact
# ---------------------------------------------------------------------------

def test_ppi_formula():
    # D=+1, M_curr=99, M_next=100  →  PPI = 2*D*(ln(M_next)-ln(M_curr)) = 2*ln(100/99)
    assert abs(compute_bar_ppi(99, 100, 1) - 2 * np.log(100 / 99)) < 1e-10


# ---------------------------------------------------------------------------
# PRS  –  Realized Spread
# ---------------------------------------------------------------------------

def test_prs_formula():
    # D=+1, P_k5=101, M_k=99  →  PRS = 2*D*(ln(P_k5)-ln(M_k)) = 2*ln(101/99)
    assert abs(compute_bar_prs(101, 99, 1) - 2 * np.log(101 / 99)) < 1e-10


# ---------------------------------------------------------------------------
# Lee-Ready trade direction
# ---------------------------------------------------------------------------

def test_lee_ready_quote_test():
    # P > M  →  D = +1 (buy)
    assert lee_ready_direction(100.5, 100, 99) == 1
    # P < M  →  D = -1 (sell)
    assert lee_ready_direction(99.5, 100, 101) == -1


# ---------------------------------------------------------------------------
# Volume-weighted aggregation
# ---------------------------------------------------------------------------

def test_volume_weighted_average():
    values = np.array([1.0, 2.0, 3.0])
    weights = np.array([1.0, 2.0, 1.0])
    result = aggregate_daily_vw(values, weights)
    expected = (1 * 1 + 2 * 2 + 3 * 1) / (1 + 2 + 1)  # = 8/4 = 2.0
    assert abs(result - 2.0) < 1e-10
