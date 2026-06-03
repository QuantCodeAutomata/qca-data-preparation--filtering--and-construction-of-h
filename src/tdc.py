"""
Portfolio construction and TDC helpers for the WSE liquidity project.

This module works with the project's canonical long-format panel data:
    DataFrame with MultiIndex (stock_id, date) and measure columns
    (e.g. PES, PPI, PQS, PRS, CQS, HLR, CSA).

The key public function is build_portfolio_series(), which aggregates the
panel data into equally-weighted portfolio time series for each size group.
The output of build_portfolio_series() feeds directly into the TDC analysis
functions in tdc_time_series.py.
"""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd


def build_portfolio_series(
    df: pd.DataFrame,
    size_classification: Union[dict, pd.Series],
) -> dict[str, dict[str, pd.Series]]:
    """Build equally-weighted portfolio time series for each size group.

    Converts a long-format panel DataFrame into group-level portfolio
    averages.  An 'all' group aggregating every stock is always included.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format panel with a two-level MultiIndex named ('stock_id', 'date').
        Columns are the measure names (e.g. 'PES', 'PQS').
        Shape: (n_stocks * n_dates) × n_measures.
    size_classification : dict or pd.Series
        Mapping stock_id → group label (e.g. 'small', 'medium', 'big').
        All stocks present as keys/index are included in the 'all' group.

    Returns
    -------
    dict[str, dict[str, pd.Series]]
        portfolio_series[group][measure] = equally-weighted portfolio Series.
        Index of each Series is the date level from the input MultiIndex.
        Always contains the key 'all' (every stock combined).

    Examples
    --------
    >>> idx = pd.MultiIndex.from_product(
    ...     [['S1', 'S2'], pd.date_range('2020-01', periods=3, freq='ME')],
    ...     names=['stock_id', 'date']
    ... )
    >>> df = pd.DataFrame({'PES': np.random.rand(6)}, index=idx)
    >>> size_cls = {'S1': 'small', 'S2': 'big'}
    >>> ps = build_portfolio_series(df, size_cls)
    >>> 'all' in ps and 'small' in ps and 'big' in ps
    True
    >>> isinstance(ps['all']['PES'], pd.Series)
    True
    """
    if isinstance(size_classification, dict):
        size_series = pd.Series(size_classification)
    else:
        size_series = size_classification

    measures = df.columns.tolist()

    # Pivot to wide format: index = date, columns = stock_id, per measure.
    # df.unstack(level='stock_id') gives MultiIndex columns (measure, stock_id).
    wide = df.unstack(level='stock_id')   # shape: (n_dates, n_measures * n_stocks)

    # Collect stock_id lists per group, plus the 'all' group.
    groups: dict[str, list] = {'all': size_series.index.tolist()}
    for stock_id, group_label in size_series.items():
        groups.setdefault(group_label, []).append(stock_id)

    result: dict[str, dict[str, pd.Series]] = {}

    for group_name, stock_ids in groups.items():
        result[group_name] = {}
        for measure in measures:
            if measure not in wide.columns.get_level_values(0):
                continue
            measure_df = wide[measure]                          # (n_dates × n_stocks)
            available = [s for s in stock_ids if s in measure_df.columns]
            if not available:
                continue
            result[group_name][measure] = measure_df[available].mean(axis=1)

    return result
