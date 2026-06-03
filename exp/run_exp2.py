"""
Experiment 2: Load synthetic data, compute and validate LF proxies (CQS, HLR, CSA).

Steps:
1. Load /workspace/project/data/daily_proxies.parquet
2. Compute portfolio averages
3. Report descriptive statistics
4. Report fraction of negative raw CSA (note: after generation, compute this)
5. Plot time series of portfolio averages
6. Save to /workspace/project/results/exp2_*.png and exp2_stats.csv
"""

import os
import sys

sys.path.insert(0, '/workspace/project')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = '/workspace/project/data'
RESULTS_DIR = '/workspace/project/results'

PROXIES = ['CQS', 'HLR', 'CSA']
PROXY_LABELS = {
    'CQS': 'Closing Quoted Spread (CQS)',
    'HLR': 'High-Low Range (HLR)',
    'CSA': 'Corwin-Schultz Spread (CSA)',
}


def load_data():
    print("Loading daily_proxies.parquet ...")
    df = pd.read_parquet(f'{DATA_DIR}/daily_proxies.parquet')
    return df


def compute_portfolio_averages(df):
    """Cross-sectional equal-weighted average at each trading date."""
    date_level = 'date' if 'date' in df.index.names else df.index.names[-1]
    port_avg = df.groupby(level=date_level)[PROXIES].mean()
    return port_avg


def compute_stats(port_avg):
    stats = port_avg.agg(
        [
            'mean',
            'median',
            lambda x: x.quantile(0.25),
            lambda x: x.quantile(0.75),
        ]
    )
    stats.index = ['mean', 'median', 'Q1', 'Q3']
    return stats


def report_negative_csa_fraction(df):
    """Fraction of stock-day observations with negative CSA before flooring."""
    raw_col = 'CSA_raw' if 'CSA_raw' in df.columns else 'CSA'
    neg_frac = (df[raw_col] < 0).mean()
    print(f"\nFraction of negative raw CSA observations: {neg_frac:.4f} ({neg_frac*100:.2f}%)")
    return neg_frac


def plot_timeseries(port_avg, out_path):
    n = len(PROXIES)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), sharex=True)

    for ax, col in zip(axes, PROXIES):
        ax.plot(port_avg.index, port_avg[col], linewidth=0.7, color='darkorange')
        ax.set_title(PROXY_LABELS[col], fontsize=11)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Date')
    fig.suptitle(
        'LF Liquidity Proxies – Equal-Weighted Portfolio Averages', fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved → {out_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load data
    df = load_data()
    print(f"Loaded shape: {df.shape}")

    # 2. Portfolio averages
    port_avg = compute_portfolio_averages(df)

    # 3. Descriptive statistics
    stats = compute_stats(port_avg)
    print("\nDescriptive Statistics – Equal-Weighted Portfolio Averages:")
    print(stats.to_string())

    # 4. Fraction of negative raw CSA
    report_negative_csa_fraction(df)

    # 5–6. Plot and save
    plot_timeseries(port_avg, f'{RESULTS_DIR}/exp2_proxy_timeseries.png')

    stats_path = f'{RESULTS_DIR}/exp2_stats.csv'
    stats.to_csv(stats_path)
    print(f"Stats saved → {stats_path}")

    print("\nExperiment 2 complete.")


if __name__ == '__main__':
    main()
