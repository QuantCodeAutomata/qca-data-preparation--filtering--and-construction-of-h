"""Test TDC analysis functions in src/tdc.py and related helpers."""

import sys

sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import pytest

from src.copulas import prob_integral_transform
from src.tdc import build_portfolio_series


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------

def test_portfolio_construction():
    # Create a tiny test panel: 3 stocks × 10 business days
    stocks = ['S1', 'S2', 'S3']
    dates = pd.date_range('2010-01-01', periods=10, freq='B')
    idx = pd.MultiIndex.from_product([stocks, dates], names=['stock_id', 'date'])
    df = pd.DataFrame(
        {'PES': np.random.rand(30), 'PQS': np.random.rand(30)}, index=idx
    )
    size_cls = {'S1': 'big', 'S2': 'medium', 'S3': 'small'}

    result = build_portfolio_series(df, size_cls)

    assert 'all' in result
    assert 'PES' in result['all']
    assert len(result['all']['PES']) == 10


# ---------------------------------------------------------------------------
# First differencing
# ---------------------------------------------------------------------------

def test_first_difference():
    # First difference of a length-100 series should have 99 observations.
    s = pd.Series(np.random.rand(100))
    ds = s.diff().dropna()
    assert len(ds) == 99


# ---------------------------------------------------------------------------
# Cross-sectional PIT (re-exported from src.copulas)
# ---------------------------------------------------------------------------

def test_cross_section_pit():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    u = prob_integral_transform(x)

    # All values must lie strictly in (0, 1)
    assert all(u > 0) and all(u < 1)

    # PIT of a strictly increasing sequence must itself be strictly increasing
    assert all(np.diff(u) > 0)
