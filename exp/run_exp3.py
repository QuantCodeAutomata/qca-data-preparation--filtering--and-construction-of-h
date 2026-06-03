"""
Experiment 3: Fama-MacBeth cross-sectional TDC analysis.

Steps:
1. Load daily_benchmarks.parquet, daily_proxies.parquet,
   monthly_benchmarks.parquet, monthly_proxies.parquet
2. Load size_classification.csv
3. Run cross-sectional TDC for Gumbel copula, all firms, daily frequency
   for all 12 benchmark-proxy pairs
4. Run for monthly frequency
5. Create results table (benchmarks × proxies)
6. Save results to /workspace/project/results/exp3_tdc_results.csv
7. Create heatmap of TDC values
8. Save to /workspace/project/results/exp3_tdc_heatmap.png

Note: For computational feasibility, run on a sample of 100 trading days first,
then extend to the full dataset.
"""

import os
import sys

sys.path.insert(0, '/workspace/project')

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.copulas import fit_copula_mle, prob_integral_transform

warnings.filterwarnings('ignore')

DATA_DIR = '/workspace/project/data'
RESULTS_DIR = '/workspace/project/results'

BENCHMARKS = ['PES', 'PPI', 'PQS', 'PRS']
PROXIES = ['CQS', 'HLR', 'CSA']
COPULA = 'gumbel'
SAMPLE_DAYS = 100          # used for fast validation run


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_panel(freq='daily'):
    suffix = 'daily' if freq == 'daily' else 'monthly'
    bench = pd.read_parquet(f'{DATA_DIR}/{suffix}_benchmarks.parquet')
    proxy = pd.read_parquet(f'{DATA_DIR}/{suffix}_proxies.parquet')
    return bench, proxy


def load_size_classification():
    return pd.read_csv(f'{DATA_DIR}/size_classification.csv', index_col='stock_id')


# ---------------------------------------------------------------------------
# Cross-sectional TDC (Fama-MacBeth style)
# ---------------------------------------------------------------------------

def cross_section_tdc_one_date(bench_t: pd.Series, proxy_t: pd.Series) -> dict:
    """
    Fit a Gumbel copula to the cross-section of N stocks on a single date.

    Implements the Fama-MacBeth step: for each date t, apply empirical PIT
    across the N stocks in the cross-section, fit the copula, and return the
    per-date TDC and theta.

    Parameters
    ----------
    bench_t : pd.Series  – benchmark values for all stocks at date t
    proxy_t : pd.Series  – proxy values for all stocks at date t

    Returns
    -------
    dict with keys 'theta', 'tdc'; or None if too few valid observations.
    """
    merged = pd.concat(
        [bench_t.rename('b'), proxy_t.rename('p')], axis=1
    ).dropna()
    if len(merged) < 10:
        return None
    u = prob_integral_transform(merged['b'].values)
    v = prob_integral_transform(merged['p'].values)
    return fit_copula_mle(u, v, COPULA)


def run_cross_sectional_tdc(bench, proxy, bench_col, proxy_col, sample_days=None):
    """
    Fama-MacBeth cross-sectional TDC: fit copula on each date's cross-section,
    then time-average the per-date TDC estimates.

    For each date t:
      1. Extract cross-section of N stocks.
      2. Apply empirical PIT across N stocks → N uniform pairs.
      3. Fit Gumbel copula via MLE → theta_t, tdc_t.
    Return mean_tdc = (1/T) * sum(tdc_t).

    Returns
    -------
    dict with keys: theta (mean), tdc (mean), n_obs (N×T), n_periods (T valid)
    """
    date_level = 'date' if 'date' in bench.index.names else bench.index.names[-1]
    dates = bench.index.get_level_values(date_level).unique().sort_values()
    if sample_days is not None:
        dates = dates[:sample_days]

    thetas, tdcs = [], []
    for date in dates:
        b_t = bench.xs(date, level=date_level)[bench_col]
        p_t = proxy.xs(date, level=date_level)[proxy_col]
        res = cross_section_tdc_one_date(b_t, p_t)
        if res is not None and not np.isnan(res['tdc']):
            thetas.append(res['theta'])
            tdcs.append(res['tdc'])

    if not tdcs:
        return {'theta': np.nan, 'tdc': np.nan, 'n_obs': 0, 'n_periods': 0}

    # Infer N from the first valid cross-section (≈141 for all firms)
    b_t0 = bench.xs(dates[0], level=date_level)[bench_col]
    p_t0 = proxy.xs(dates[0], level=date_level)[proxy_col]
    n_stocks = pd.concat([b_t0.rename('b'), p_t0.rename('p')], axis=1).dropna().shape[0]

    return {
        'theta': float(np.mean(thetas)),
        'tdc':   float(np.mean(tdcs)),
        'n_obs': n_stocks * len(tdcs),
        'n_periods': len(tdcs),
    }


# ---------------------------------------------------------------------------
# Results table and heatmap
# ---------------------------------------------------------------------------

def build_results_table(bench, proxy, sample_days=None, tag=''):
    rows = []
    for b_col in BENCHMARKS:
        for p_col in PROXIES:
            print(f"  {tag}{b_col} × {p_col} ...", end=' ', flush=True)
            res = run_cross_sectional_tdc(bench, proxy, b_col, p_col, sample_days)
            print(
                f"TDC={res['tdc']:.4f}, θ={res['theta']:.4f}, "
                f"T={res['n_periods']} periods"
            )
            rows.append(
                {
                    'benchmark': b_col,
                    'proxy': p_col,
                    'theta': res['theta'],
                    'tdc': res['tdc'],
                    'n_obs': res['n_obs'],
                    'n_periods': res['n_periods'],
                }
            )
    return pd.DataFrame(rows)


def tdc_heatmap(results_df, title, out_path):
    pivot = results_df.pivot(index='benchmark', columns='proxy', values='tdc')
    pivot = pivot.reindex(index=BENCHMARKS, columns=PROXIES)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='TDC (λ_U)')

    ax.set_xticks(range(len(PROXIES)))
    ax.set_xticklabels(PROXIES)
    ax.set_yticks(range(len(BENCHMARKS)))
    ax.set_yticklabels(BENCHMARKS)

    for i, b in enumerate(BENCHMARKS):
        for j, p in enumerate(PROXIES):
            val = pivot.loc[b, p]
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=10,
                    color='black' if val < 0.6 else 'white')

    ax.set_title(title, fontsize=12)
    ax.set_xlabel('LF Proxy')
    ax.set_ylabel('HF Benchmark')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Heatmap saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load data
    print("Loading daily data ...")
    bench_d, proxy_d = load_panel('daily')
    print(f"  daily_benchmarks: {bench_d.shape}")
    print(f"  daily_proxies:    {proxy_d.shape}")

    print("Loading monthly data ...")
    bench_m, proxy_m = load_panel('monthly')
    print(f"  monthly_benchmarks: {bench_m.shape}")
    print(f"  monthly_proxies:    {proxy_m.shape}")

    size_cls = load_size_classification()
    print(f"  size_classification: {len(size_cls)} stocks")

    all_results = []

    # 3. Daily – sample run (100 days) for fast validation
    print(f"\n[Daily – sample {SAMPLE_DAYS} days] Computing cross-sectional TDC ...")
    res_daily_sample = build_results_table(
        bench_d, proxy_d, sample_days=SAMPLE_DAYS, tag='[daily-sample] '
    )
    res_daily_sample['frequency'] = 'daily_sample'

    # Daily – full dataset
    print(f"\n[Daily – full] Computing cross-sectional TDC ...")
    res_daily = build_results_table(bench_d, proxy_d, sample_days=None, tag='[daily] ')
    res_daily['frequency'] = 'daily'

    # 4. Monthly – full dataset
    print(f"\n[Monthly – full] Computing cross-sectional TDC ...")
    res_monthly = build_results_table(bench_m, proxy_m, sample_days=None, tag='[monthly] ')
    res_monthly['frequency'] = 'monthly'

    all_results = pd.concat([res_daily_sample, res_daily, res_monthly], ignore_index=True)

    # 5–6. Save combined results
    out_csv = f'{RESULTS_DIR}/exp3_tdc_results.csv'
    all_results.to_csv(out_csv, index=False)
    print(f"\nResults saved → {out_csv}")

    print("\nDaily TDC table (full):")
    pivot_d = res_daily.pivot(index='benchmark', columns='proxy', values='tdc')
    print(pivot_d.reindex(index=BENCHMARKS, columns=PROXIES).to_string())

    print("\nMonthly TDC table:")
    pivot_m = res_monthly.pivot(index='benchmark', columns='proxy', values='tdc')
    print(pivot_m.reindex(index=BENCHMARKS, columns=PROXIES).to_string())

    # 7–8. Heatmaps
    tdc_heatmap(
        res_daily,
        'Cross-Sectional TDC – Gumbel Copula (Daily)',
        f'{RESULTS_DIR}/exp3_tdc_heatmap.png',
    )
    tdc_heatmap(
        res_monthly,
        'Cross-Sectional TDC – Gumbel Copula (Monthly)',
        f'{RESULTS_DIR}/exp3_tdc_heatmap_monthly.png',
    )

    print("\nExperiment 3 complete.")


if __name__ == '__main__':
    main()
