"""
Portfolio time-series TDC analysis (exp_4).

For each size group, equally-weighted portfolios are formed from the
constituent stocks.  A single copula MLE is then fitted to the full
time series of (portfolio_benchmark, portfolio_proxy) pairs after
applying the probability integral transform (PIT).

Expected input shapes
---------------------
daily_df : pd.DataFrame
    MultiIndex columns: level 0 = measure name, level 1 = stock ID.
    Index is a DatetimeIndex.
size_classification : pd.Series
    Index = stock ID, values = group label (e.g. 'small', 'large').
portfolio_series : dict[str, dict[str, pd.Series]]
    Outer key = group label, inner key = measure name, value = equally-
    weighted portfolio time series.

Output — run_time_series_tdc
----------------------------
results : nested dict
    results[copula][benchmark][proxy][group][frequency]
    Leaf: {'theta': float, 'tdc': float, 'success': bool, 'log_likelihood': float}

Output — run_falk_michel_analysis
---------------------------------
pd.DataFrame with columns:
    [benchmark, proxy, group, threshold_pct, m_obs, NP_stat, z_NP, p_value, reject_H0]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .copulas import falk_michel_test, fit_copula_mle, prob_integral_transform
    from .tdc import build_portfolio_series
except ImportError:  # fallback for direct execution from src/ directory
    from copulas import falk_michel_test, fit_copula_mle, prob_integral_transform  # type: ignore[no-redef]
    from tdc import build_portfolio_series  # type: ignore[no-redef]

# Resample frequencies
_FREQ_MAP: dict[str, str] = {
    'D': 'daily',
    'W': 'weekly',
    'ME': 'monthly',
}


# ─────────────────────────────────────────────────────────────────────────────
# Time-series TDC
# ─────────────────────────────────────────────────────────────────────────────

def _resample_series(series: pd.Series, freq: str) -> pd.Series:
    """Resample a time series using sum aggregation.

    Parameters
    ----------
    series : pd.Series
        Time series with a DatetimeIndex.
    freq : str
        Pandas offset alias ('D', 'W', 'ME', …).

    Returns
    -------
    pd.Series
        Resampled series with NaN-only periods dropped.
    """
    if freq == 'D':
        return series
    return series.resample(freq).sum(min_count=1).dropna()


def run_time_series_tdc(
    portfolio_series: dict[str, dict[str, pd.Series]],
    copulas_list: list[str] = None,
    benchmarks: list[str] = None,
    proxies: list[str] = None,
    frequencies: list[str] = None,
) -> dict:
    """Fit copula to the full time series of portfolio (benchmark, proxy) pairs.

    Steps for each (copula, benchmark, proxy, group, frequency):
    1. Extract portfolio time series and take first differences (changes).
    2. Align benchmark and proxy on common dates; drop joint NaN rows.
    3. Apply PIT over the full time series.
    4. Fit a single copula MLE on the T uniform pairs.

    Parameters
    ----------
    portfolio_series : dict[str, dict[str, pd.Series]]
        Output of build_portfolio_series.
        portfolio_series[group][measure] = pd.Series.
    copulas_list : list[str], optional
        Copulas to fit. Defaults to ['gumbel', 'joe', 'husler_reiss'].
    benchmarks : list[str], optional
        Measure names to use as benchmarks.  Defaults to all measures.
    proxies : list[str], optional
        Measure names to use as proxies.  Defaults to all measures.
    frequencies : list[str], optional
        Pandas offset aliases, e.g. ['D', 'W', 'ME'].
        Defaults to ['D', 'W', 'ME'].

    Returns
    -------
    dict
        Nested: results[copula][benchmark][proxy][group][frequency]
        Each leaf: {'theta': float, 'tdc': float, 'success': bool,
                    'log_likelihood': float}
    """
    if copulas_list is None:
        copulas_list = ['gumbel', 'joe', 'husler_reiss']
    if frequencies is None:
        frequencies = ['D', 'W', 'ME']

    # Infer available measures from the first group
    all_measures: list[str] = []
    for group_dict in portfolio_series.values():
        all_measures = list(group_dict.keys())
        break

    if benchmarks is None:
        benchmarks = all_measures
    if proxies is None:
        proxies = all_measures

    groups = list(portfolio_series.keys())
    results: dict = {}

    for copula in copulas_list:
        results[copula] = {}
        for bench_name in benchmarks:
            results[copula][bench_name] = {}
            for proxy_name in proxies:
                results[copula][bench_name][proxy_name] = {}
                for group in groups:
                    results[copula][bench_name][proxy_name][group] = {}
                    g_series = portfolio_series.get(group, {})

                    if bench_name not in g_series or proxy_name not in g_series:
                        for freq in frequencies:
                            freq_label = _FREQ_MAP.get(freq, freq)
                            results[copula][bench_name][proxy_name][group][freq_label] = {
                                'theta': np.nan,
                                'tdc': np.nan,
                                'success': False,
                                'log_likelihood': np.nan,
                            }
                        continue

                    for freq in frequencies:
                        freq_label = _FREQ_MAP.get(freq, freq)

                        # First differences of resampled series
                        bench_s = _resample_series(g_series[bench_name], freq).diff().dropna()
                        proxy_s = _resample_series(g_series[proxy_name], freq).diff().dropna()

                        common = bench_s.index.intersection(proxy_s.index)
                        b = bench_s.loc[common]
                        p = proxy_s.loc[common]
                        valid = b.notna() & p.notna()
                        b = b[valid]
                        p = p[valid]

                        failure = {
                            'theta': np.nan, 'tdc': np.nan,
                            'success': False, 'log_likelihood': np.nan,
                        }

                        if len(b) < 10:
                            results[copula][bench_name][proxy_name][group][freq_label] = failure
                            continue

                        u = prob_integral_transform(b.values)
                        v = prob_integral_transform(p.values)
                        fit = fit_copula_mle(u, v, copula)
                        results[copula][bench_name][proxy_name][group][freq_label] = fit

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Falk-Michel analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_falk_michel_analysis(
    portfolio_series: dict[str, dict[str, pd.Series]],
    benchmarks: list[str] = None,
    proxies: list[str] = None,
    threshold_pcts: list[float] = None,
    freq: str = 'D',
) -> pd.DataFrame:
    """Run Falk-Michel tail-independence tests for all benchmark-proxy pairs.

    For each combination of (benchmark, proxy, group, threshold_pct):
    1. Take first differences of the portfolio time series.
    2. Apply PIT to obtain approximate Uniform(0,1) margins.
    3. Run the Falk-Michel nonparametric upper-tail-independence test.

    Parameters
    ----------
    portfolio_series : dict[str, dict[str, pd.Series]]
        Output of build_portfolio_series.
    benchmarks : list[str], optional
        Measure names to use as benchmarks.  Defaults to all measures.
    proxies : list[str], optional
        Measure names to use as proxies.  Defaults to all measures.
    threshold_pcts : list[float], optional
        Percentile thresholds for tail selection.
        Defaults to [0.90, 0.95].
    freq : str, optional
        Pandas offset alias for resampling before differencing (default 'D').

    Returns
    -------
    pd.DataFrame
        Columns: [benchmark, proxy, group, threshold_pct, m_obs,
                  NP_stat, z_NP, p_value, reject_H0]
        One row per (benchmark, proxy, group, threshold_pct) combination.
    """
    if threshold_pcts is None:
        threshold_pcts = [0.90, 0.95]

    all_measures: list[str] = []
    for group_dict in portfolio_series.values():
        all_measures = list(group_dict.keys())
        break

    if benchmarks is None:
        benchmarks = all_measures
    if proxies is None:
        proxies = all_measures

    groups = list(portfolio_series.keys())
    records: list[dict] = []

    for bench_name in benchmarks:
        for proxy_name in proxies:
            for group in groups:
                g_series = portfolio_series.get(group, {})
                if bench_name not in g_series or proxy_name not in g_series:
                    continue

                bench_s = _resample_series(g_series[bench_name], freq).diff().dropna()
                proxy_s = _resample_series(g_series[proxy_name], freq).diff().dropna()

                common = bench_s.index.intersection(proxy_s.index)
                b = bench_s.loc[common]
                p = proxy_s.loc[common]
                valid = b.notna() & p.notna()
                b = b[valid].values
                p = p[valid].values

                if len(b) < 10:
                    for thr in threshold_pcts:
                        records.append({
                            'benchmark': bench_name,
                            'proxy': proxy_name,
                            'group': group,
                            'threshold_pct': thr,
                            'm_obs': 0,
                            'NP_stat': np.nan,
                            'z_NP': np.nan,
                            'p_value': np.nan,
                            'reject_H0': False,
                        })
                    continue

                u = prob_integral_transform(b)
                v = prob_integral_transform(p)

                for thr in threshold_pcts:
                    res = falk_michel_test(u, v, threshold_pct=thr)
                    records.append({
                        'benchmark': bench_name,
                        'proxy': proxy_name,
                        'group': group,
                        'threshold_pct': thr,
                        'm_obs': res['m'],
                        'NP_stat': res['NP'],
                        'z_NP': res['z_NP'],
                        'p_value': res['p_value'],
                        'reject_H0': res['reject_H0'],
                    })

    return pd.DataFrame(records)
