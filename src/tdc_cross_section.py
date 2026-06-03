"""
Fama-MacBeth cross-sectional TDC analysis (exp_3).

For each date t we observe N stocks with both a benchmark measure and a proxy
measure.  The empirical PIT is applied across the N stocks to obtain uniform
margins, a bivariate copula is fitted via MLE, and the resulting TDC is
recorded.  Estimates are then averaged across dates.

Expected input shapes
---------------------
daily_benchmarks_df : dict[str, pd.DataFrame]
    Keys are benchmark names.  Each DataFrame has shape (T_dates, N_stocks)
    with a DatetimeIndex and stock IDs as columns.
daily_proxies_df : dict[str, pd.DataFrame]
    Same structure for proxy measures.
size_classification : pd.Series
    Index = stock ID, values = group label (e.g. 'small', 'large').
    Only stocks present in both a benchmark and proxy DataFrame *and* in
    size_classification are used.

Output
------
results : nested dict
    results[copula][benchmark][proxy][group][frequency]
    Each leaf is a dict with keys:
        mean_tdc   : float  — time-averaged TDC
        mean_theta : float  — time-averaged theta
        n_dates    : int    — number of valid dates used
        all_tdc    : list   — per-date TDC values (nan for failed fits)
"""

from __future__ import annotations

import warnings
from typing import Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from .copulas import fit_copula_mle, prob_integral_transform
except ImportError:  # fallback for direct execution from src/ directory
    from copulas import fit_copula_mle, prob_integral_transform  # type: ignore[no-redef]

# Resample frequencies: pandas offset alias → human label
_FREQ_MAP: dict[str, str] = {
    'D': 'daily',
    'W': 'weekly',
    'ME': 'monthly',
}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resample_df(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample a (T × N) DataFrame to a lower frequency.

    Uses sum aggregation (suitable for return data).  Rows with all-NaN
    are dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Time-series DataFrame with a DatetimeIndex.
    freq : str
        Pandas offset alias ('D', 'W', 'ME', …).

    Returns
    -------
    pd.DataFrame
        Resampled DataFrame.
    """
    if freq == 'D':
        return df
    return df.resample(freq).sum(min_count=1).dropna(how='all')


def _cross_section_fit(
    bench_series: pd.Series,
    proxy_series: pd.Series,
    copula: str,
) -> dict:
    """Apply PIT then MLE copula fit to a single cross-section.

    Parameters
    ----------
    bench_series : pd.Series
        Benchmark measure across N stocks on one date.
    proxy_series : pd.Series
        Proxy measure across N stocks on the same date.
    copula : str
        One of 'gumbel', 'joe', 'husler_reiss'.

    Returns
    -------
    dict
        MLE result as returned by fit_copula_mle, or failure dict if
        insufficient observations.
    """
    common = bench_series.index.intersection(proxy_series.index)
    b = bench_series.loc[common].dropna()
    p = proxy_series.loc[common].dropna()
    common = b.index.intersection(p.index)

    failure = {'theta': np.nan, 'tdc': np.nan, 'success': False, 'log_likelihood': np.nan}
    if len(common) < 10:
        return failure

    u = prob_integral_transform(b.loc[common].values)
    v = prob_integral_transform(p.loc[common].values)
    return fit_copula_mle(u, v, copula)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_cross_section_tdc(
    daily_benchmarks_df: dict[str, pd.DataFrame],
    daily_proxies_df: dict[str, pd.DataFrame],
    size_classification: pd.Series,
    copulas_list: list[str] = None,
    frequencies: list[str] = None,
) -> dict:
    """Fama-MacBeth cross-sectional TDC analysis.

    For each combination of (copula, benchmark, proxy, group, frequency):
    1. Resample benchmark and proxy DataFrames to the target frequency.
    2. For every date, select stocks in the size group, apply cross-sectional
       PIT, and fit the copula via MLE.
    3. Average the TDC and theta over all valid dates.

    Parameters
    ----------
    daily_benchmarks_df : dict[str, pd.DataFrame]
        Benchmark DataFrames keyed by name.  Shape (T_dates, N_stocks).
    daily_proxies_df : dict[str, pd.DataFrame]
        Proxy DataFrames keyed by name.  Same structure.
    size_classification : pd.Series
        Mapping stock_id → group label.
    copulas_list : list[str], optional
        Subset of ['gumbel', 'joe', 'husler_reiss'] to use.
        Defaults to all three.
    frequencies : list[str], optional
        Pandas offset aliases to evaluate, e.g. ['D', 'W', 'ME'].
        Defaults to ['D', 'W', 'ME'].

    Returns
    -------
    dict
        Nested structure: results[copula][benchmark][proxy][group][frequency]
        where each leaf contains:
            mean_tdc   : float
            mean_theta : float
            n_dates    : int
            all_tdc    : list[float]
    """
    if copulas_list is None:
        copulas_list = ['gumbel', 'joe', 'husler_reiss']
    if frequencies is None:
        frequencies = ['D', 'W', 'ME']

    groups = size_classification.unique().tolist()
    results: dict = {}

    for copula in copulas_list:
        results[copula] = {}
        for bench_name, bench_df in daily_benchmarks_df.items():
            results[copula][bench_name] = {}
            for proxy_name, proxy_df in daily_proxies_df.items():
                results[copula][bench_name][proxy_name] = {}
                for group in groups:
                    group_stocks = size_classification[
                        size_classification == group
                    ].index.tolist()
                    results[copula][bench_name][proxy_name][group] = {}
                    for freq in frequencies:
                        freq_label = _FREQ_MAP.get(freq, freq)

                        bench_r = _resample_df(
                            bench_df.reindex(columns=group_stocks).dropna(
                                how='all', axis=1
                            ),
                            freq,
                        )
                        proxy_r = _resample_df(
                            proxy_df.reindex(columns=group_stocks).dropna(
                                how='all', axis=1
                            ),
                            freq,
                        )
                        common_dates = bench_r.index.intersection(proxy_r.index)

                        tdc_list: list[float] = []
                        theta_list: list[float] = []

                        for date in common_dates:
                            res = _cross_section_fit(
                                bench_r.loc[date],
                                proxy_r.loc[date],
                                copula,
                            )
                            tdc_list.append(res['tdc'])
                            theta_list.append(res['theta'])

                        valid_tdc = [x for x in tdc_list if np.isfinite(x)]
                        valid_theta = [x for x in theta_list if np.isfinite(x)]

                        results[copula][bench_name][proxy_name][group][freq_label] = {
                            'mean_tdc': float(np.mean(valid_tdc)) if valid_tdc else np.nan,
                            'mean_theta': float(np.mean(valid_theta)) if valid_theta else np.nan,
                            'n_dates': len(valid_tdc),
                            'all_tdc': tdc_list,
                        }

    return results


def compute_spearman_cross_section(
    daily_bench_df: pd.DataFrame,
    daily_proxy_df: pd.DataFrame,
    size_classification: pd.Series,
) -> pd.DataFrame:
    """Compute Spearman rank correlations for a benchmark/proxy pair.

    For each (group, date) combination, the cross-sectional Spearman
    correlation between the benchmark and proxy measures is computed.
    Results are averaged over time.

    Parameters
    ----------
    daily_bench_df : pd.DataFrame
        Benchmark measures with shape (T_dates, N_stocks).
    daily_proxy_df : pd.DataFrame
        Proxy measures with shape (T_dates, N_stocks).
    size_classification : pd.Series
        Mapping stock_id → group label.

    Returns
    -------
    pd.DataFrame
        Columns: ['group', 'mean_spearman', 'std_spearman', 'n_dates'].
        One row per unique group.
    """
    groups = size_classification.unique().tolist()
    records = []

    for group in groups:
        group_stocks = size_classification[
            size_classification == group
        ].index.tolist()

        bench_g = daily_bench_df.reindex(columns=group_stocks)
        proxy_g = daily_proxy_df.reindex(columns=group_stocks)
        common_dates = bench_g.index.intersection(proxy_g.index)

        rhos: list[float] = []
        for date in common_dates:
            b = bench_g.loc[date].dropna()
            p = proxy_g.loc[date].dropna()
            common_stocks = b.index.intersection(p.index)
            if len(common_stocks) < 5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rho, _ = spearmanr(b.loc[common_stocks], p.loc[common_stocks])
            if np.isfinite(rho):
                rhos.append(rho)

        records.append({
            'group': group,
            'mean_spearman': float(np.mean(rhos)) if rhos else np.nan,
            'std_spearman': float(np.std(rhos, ddof=1)) if len(rhos) > 1 else np.nan,
            'n_dates': len(rhos),
        })

    return pd.DataFrame(records)
