"""
Experiment 4: Portfolio time-series TDC + Falk-Michel test.

Steps:
1. Load all panel data (daily and monthly benchmarks and proxies)
2. Build equal-weighted portfolio series (EW average across stocks)
3. Compute first differences
4. Run copula MLE on full time series for all 3 copulas × 12 pairs
5. Run Falk-Michel test at 90th and 95th percentile
6. Save results to /workspace/project/results/exp4_*.csv
7. Create bar chart of TDC values by proxy
8. Save to /workspace/project/results/exp4_tdc_comparison.png
"""

import os
import sys

sys.path.insert(0, '/workspace/project')

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.copulas import falk_michel_test, fit_copula_mle, prob_integral_transform

warnings.filterwarnings('ignore')

DATA_DIR = '/workspace/project/data'
RESULTS_DIR = '/workspace/project/results'

BENCHMARKS = ['PES', 'PPI', 'PQS', 'PRS']
PROXIES = ['CQS', 'HLR', 'CSA']
COPULAS = ['gumbel', 'joe', 'husler_reiss']
FM_THRESHOLDS = [0.90, 0.95]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_panel(freq='daily'):
    suffix = 'daily' if freq == 'daily' else 'monthly'
    bench = pd.read_parquet(f'{DATA_DIR}/{suffix}_benchmarks.parquet')
    proxy = pd.read_parquet(f'{DATA_DIR}/{suffix}_proxies.parquet')
    return bench, proxy


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------

def build_portfolio_series(df, cols):
    """Equal-weighted cross-sectional average → time series DataFrame."""
    date_level = 'date' if 'date' in df.index.names else df.index.names[-1]
    return df.groupby(level=date_level)[cols].mean()


def first_difference(series):
    """First-difference a DataFrame of portfolio series, drop NaN."""
    return series.diff().dropna()


# ---------------------------------------------------------------------------
# TDC analysis
# ---------------------------------------------------------------------------

def analyse_pair(bench_ts, proxy_ts, bench_col, proxy_col, copula_name):
    """
    Fit a copula to PIT-transformed first-differenced portfolio series.

    Returns
    -------
    dict with theta, tdc, copula, n_obs, and Falk-Michel test results.
    """
    joined = pd.concat(
        [bench_ts[bench_col].rename('b'), proxy_ts[proxy_col].rename('p')], axis=1
    ).dropna()

    u = prob_integral_transform(joined['b'].values)
    v = prob_integral_transform(joined['p'].values)

    mle = fit_copula_mle(u, v, copula_name)

    fm_results = {}
    for thr in FM_THRESHOLDS:
        fm = falk_michel_test(u, v, thr)
        fm_results[f'fm_stat_{int(thr*100)}'] = fm['NP']
        fm_results[f'fm_pval_{int(thr*100)}'] = fm['p_value']
        fm_results[f'fm_m_{int(thr*100)}'] = fm['m']

    return {
        'benchmark': bench_col,
        'proxy': proxy_col,
        'copula': copula_name,
        'theta': mle['theta'],
        'tdc': mle['tdc'],
        'n_obs': len(u),
        **fm_results,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_tdc_barchart(results_df, freq_tag, out_path):
    """Bar chart of TDC values grouped by proxy, one panel per benchmark."""
    copula_colors = {'gumbel': 'steelblue', 'joe': 'darkorange', 'husler_reiss': 'seagreen'}
    n_bench = len(BENCHMARKS)
    fig, axes = plt.subplots(1, n_bench, figsize=(4 * n_bench, 5), sharey=True)

    for ax, bench in zip(axes, BENCHMARKS):
        sub = results_df[results_df['benchmark'] == bench]
        x = np.arange(len(PROXIES))
        width = 0.25
        for k, cop in enumerate(COPULAS):
            cop_sub = sub[sub['copula'] == cop].set_index('proxy')
            vals = [cop_sub.loc[p, 'tdc'] if p in cop_sub.index else 0 for p in PROXIES]
            ax.bar(x + k * width, vals, width, label=cop, color=copula_colors[cop], alpha=0.85)

        ax.set_xticks(x + width)
        ax.set_xticklabels(PROXIES, fontsize=9)
        ax.set_title(bench, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_ylabel('TDC (λ_U)' if bench == BENCHMARKS[0] else '')
        ax.grid(axis='y', alpha=0.3)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=copula_colors[c], alpha=0.85) for c in COPULAS
    ]
    fig.legend(handles, COPULAS, title='Copula', loc='upper right', fontsize=9)
    fig.suptitle(
        f'Portfolio Time-Series TDC by Copula – {freq_tag}', fontsize=13
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load data
    print("Loading daily panel data ...")
    bench_d, proxy_d = load_panel('daily')
    print(f"  daily_benchmarks: {bench_d.shape}")
    print(f"  daily_proxies:    {proxy_d.shape}")

    print("Loading monthly panel data ...")
    bench_m, proxy_m = load_panel('monthly')
    print(f"  monthly_benchmarks: {bench_m.shape}")
    print(f"  monthly_proxies:    {proxy_m.shape}")

    all_results = []

    for freq, (bench_raw, proxy_raw) in [('daily', (bench_d, proxy_d)),
                                          ('monthly', (bench_m, proxy_m))]:
        print(f"\n[{freq.upper()}] Building portfolio series ...")
        bench_port = build_portfolio_series(bench_raw, BENCHMARKS)
        proxy_port = build_portfolio_series(proxy_raw, PROXIES)

        # 2–3. First differences
        bench_diff = first_difference(bench_port)
        proxy_diff = first_difference(proxy_port)

        print(f"  Portfolio series length after diff: {len(bench_diff)}")

        # 4–5. Copula MLE + Falk-Michel for all 3 copulas × 12 pairs
        for b_col in BENCHMARKS:
            for p_col in PROXIES:
                for cop in COPULAS:
                    print(
                        f"  {b_col} × {p_col} [{cop}] ...", end=' ', flush=True
                    )
                    row = analyse_pair(bench_diff, proxy_diff, b_col, p_col, cop)
                    row['frequency'] = freq
                    all_results.append(row)
                    print(f"TDC={row['tdc']:.4f}")

    results_df = pd.DataFrame(all_results)

    # 6. Save results
    out_csv = f'{RESULTS_DIR}/exp4_tdc_fm_results.csv'
    results_df.to_csv(out_csv, index=False)
    print(f"\nFull results saved → {out_csv}")

    # Save Falk-Michel summary separately
    fm_cols = ['frequency', 'benchmark', 'proxy', 'copula'] + [
        c for c in results_df.columns if c.startswith('fm_')
    ]
    fm_df = results_df[fm_cols]
    fm_path = f'{RESULTS_DIR}/exp4_falk_michel.csv'
    fm_df.to_csv(fm_path, index=False)
    print(f"Falk-Michel results saved → {fm_path}")

    # 7–8. Bar charts for each frequency
    for freq in ['daily', 'monthly']:
        sub = results_df[results_df['frequency'] == freq]
        plot_tdc_barchart(
            sub,
            freq.capitalize(),
            f'{RESULTS_DIR}/exp4_tdc_comparison_{freq}.png',
        )

    # Print summary tables
    for freq in ['daily', 'monthly']:
        print(f"\nTDC summary – {freq} (Gumbel copula):")
        sub = results_df[(results_df['frequency'] == freq) & (results_df['copula'] == 'gumbel')]
        pivot = sub.pivot(index='benchmark', columns='proxy', values='tdc')
        print(pivot.reindex(index=BENCHMARKS, columns=PROXIES).to_string())

    print("\nExperiment 4 complete.")


if __name__ == '__main__':
    main()
