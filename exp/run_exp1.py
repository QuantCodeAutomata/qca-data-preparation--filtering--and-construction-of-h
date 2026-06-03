"""
Experiment 1: Load synthetic data, compute and validate HF benchmarks (PES, PPI, PQS, PRS).

Steps:
1. Load data from /workspace/project/data/daily_benchmarks.parquet
2. Load trading_calendar.csv
3. Compute descriptive statistics (mean, median, Q1, Q3) for portfolio averages
4. Validate shape: (141*2736, 4)
5. Print and save results
6. Plot time series of portfolio averages (4 subplots)
7. Save plot to /workspace/project/results/exp1_benchmark_timeseries.png
8. Save stats to /workspace/project/results/exp1_stats.csv
"""

import os
import sys

sys.path.insert(0, '/workspace/project')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = '/workspace/project/data'
RESULTS_DIR = '/workspace/project/results'

BENCHMARKS = ['PES', 'PPI', 'PQS', 'PRS']
BENCHMARK_LABELS = {
    'PES': 'Effective Spread (PES)',
    'PPI': 'Price Impact (PPI)',
    'PQS': 'Quoted Spread (PQS)',
    'PRS': 'Realized Spread (PRS)',
}

EXPECTED_STOCKS = 141
EXPECTED_DAYS = 2736
EXPECTED_COLS = 4


def load_data():
    print("Loading daily_benchmarks.parquet ...")
    df = pd.read_parquet(f'{DATA_DIR}/daily_benchmarks.parquet')

    print("Loading trading_calendar.csv ...")
    calendar = pd.read_csv(f'{DATA_DIR}/trading_calendar.csv', parse_dates=['date'])

    return df, calendar


def validate_shape(df):
    expected = (EXPECTED_STOCKS * EXPECTED_DAYS, EXPECTED_COLS)
    if df.shape != expected:
        raise ValueError(f"Shape mismatch: expected {expected}, got {df.shape}")
    print(f"Shape validated: {df.shape}  ({EXPECTED_STOCKS} stocks × {EXPECTED_DAYS} days × {EXPECTED_COLS} benchmarks)")


def compute_portfolio_averages(df):
    """Cross-sectional equal-weighted average at each trading date."""
    date_level = 'date' if 'date' in df.index.names else df.index.names[-1]
    port_avg = df.groupby(level=date_level)[BENCHMARKS].mean()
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


def plot_timeseries(port_avg, out_path):
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    for ax, col in zip(axes, BENCHMARKS):
        ax.plot(port_avg.index, port_avg[col], linewidth=0.7, color='steelblue')
        ax.set_title(BENCHMARK_LABELS[col], fontsize=11)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Date')
    fig.suptitle(
        'HF Liquidity Benchmarks – Equal-Weighted Portfolio Averages', fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved → {out_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1–2. Load data and calendar
    df, calendar = load_data()

    # 3–4. Validate shape
    validate_shape(df)

    # 5. Portfolio averages and descriptive statistics
    port_avg = compute_portfolio_averages(df)
    stats = compute_stats(port_avg)

    print("\nDescriptive Statistics – Equal-Weighted Portfolio Averages:")
    print(stats.to_string())

    # 6. Save stats
    stats_path = f'{RESULTS_DIR}/exp1_stats.csv'
    stats.to_csv(stats_path)
    print(f"\nStats saved → {stats_path}")

    # 7–8. Plot and save time series
    plot_timeseries(port_avg, f'{RESULTS_DIR}/exp1_benchmark_timeseries.png')

    print("\nExperiment 1 complete.")


if __name__ == '__main__':
    main()
