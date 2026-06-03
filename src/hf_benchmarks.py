"""
High-frequency liquidity benchmarks for WSE research.

Bar-level formulas (all proportional, expressed as decimals):
  PES_k = 2 * D_k * (ln(P_k)  - ln(M_k))          effective half-spread
  PPI_k = 2 * D_k * (ln(M_k5) - ln(M_k))          permanent price impact
  PQS_k = 2 * (Ask_k - Bid_k) / (Ask_k + Bid_k)   quoted half-spread
  PRS_k = 2 * D_k * (ln(P_k5) - ln(M_k))          realized half-spread

Daily values are volume-weighted averages across the ~78 five-minute bars.
Monthly values are simple averages of valid daily observations.

Notation
--------
P_k   : transaction price at bar k
M_k   : midquote at bar k  = (Ask_k + Bid_k) / 2
D_k   : Lee-Ready trade direction (+1 buy, -1 sell)
M_k5  : midquote at bar k+1 (next 5-min bar)
P_k5  : transaction price at bar k+1
V_k   : volume at bar k (used as weight)
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Bar-level scalar functions
# ---------------------------------------------------------------------------

def compute_bar_pes(P_k: float, M_k: float, D_k: int) -> float:
    """
    Proportional Effective Spread for a single bar.

    PES = 2 * D * (ln P - ln M)
    Returns np.nan if P_k or M_k is non-positive.
    """
    if P_k <= 0 or M_k <= 0:
        return np.nan
    return 2.0 * D_k * (np.log(P_k) - np.log(M_k))


def compute_bar_ppi(M_k: float, M_k5: float, D_k: int) -> float:
    """
    Proportional Price Impact for a single bar.

    PPI = 2 * D * (ln M_{k+5} - ln M_k)
    Returns np.nan for the last bar of the day (M_k5 unavailable) or
    non-positive inputs.
    """
    if M_k <= 0 or M_k5 <= 0 or np.isnan(M_k5):
        return np.nan
    return 2.0 * D_k * (np.log(M_k5) - np.log(M_k))


def compute_bar_pqs(P_Ask_k: float, P_Bid_k: float) -> float:
    """
    Proportional Quoted Spread for a single bar.

    PQS = 2 * (Ask - Bid) / (Ask + Bid)
    Returns np.nan if Ask <= Bid or either price is non-positive.
    """
    if P_Ask_k <= 0 or P_Bid_k <= 0 or P_Ask_k <= P_Bid_k:
        return np.nan
    return 2.0 * (P_Ask_k - P_Bid_k) / (P_Ask_k + P_Bid_k)


def compute_bar_prs(P_k5: float, M_k: float, D_k: int) -> float:
    """
    Proportional Realized Spread for a single bar.

    PRS = 2 * D * (ln P_{k+5} - ln M_k)
    Returns np.nan for the last bar of the day (P_k5 unavailable) or
    non-positive inputs.
    """
    if M_k <= 0 or P_k5 <= 0 or np.isnan(P_k5):
        return np.nan
    return 2.0 * D_k * (np.log(P_k5) - np.log(M_k))


# ---------------------------------------------------------------------------
# Trade direction
# ---------------------------------------------------------------------------

def lee_ready_direction(P_k: float, M_k: float, P_prev: float) -> int:
    """
    Lee-Ready (1991) trade direction classifier.

    Quote rule: compare transaction price to midquote.
      P_k > M_k  →  +1 (buyer-initiated)
      P_k < M_k  →  -1 (seller-initiated)
    Tick rule (tie-break when P_k == M_k):
      P_k > P_prev → +1
      P_k < P_prev → -1
      otherwise    → -1 (conservative default)
    """
    if P_k > M_k:
        return 1
    if P_k < M_k:
        return -1
    # Tick rule tie-break
    if not np.isnan(P_prev) and P_k > P_prev:
        return 1
    return -1


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_daily_vw(values: np.ndarray, volumes: np.ndarray) -> float:
    """
    Volume-weighted average of *values* using *volumes* as weights.

    NaN entries in *values* are excluded.  Returns np.nan if total weight is
    zero or all values are NaN.
    """
    values = np.asarray(values, dtype=float)
    volumes = np.asarray(volumes, dtype=float)
    mask = ~np.isnan(values) & (volumes > 0)
    w = volumes[mask]
    v = values[mask]
    total_w = w.sum()
    if total_w == 0:
        return np.nan
    return float(np.dot(v, w) / total_w)


def aggregate_monthly_simple(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse a daily benchmark DataFrame to calendar-month averages.

    Parameters
    ----------
    daily_df : DataFrame
        MultiIndex (stock_id, date) with columns [PES, PPI, PQS, PRS].
        The *date* level must be date-like.

    Returns
    -------
    DataFrame
        MultiIndex (stock_id, year_month) where year_month is a
        (year, month) tuple, columns [PES, PPI, PQS, PRS].
    """
    df = daily_df.copy()
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].apply(lambda d: (d.year, d.month))
    monthly = (
        df.groupby(["stock_id", "year_month"])[["PES", "PPI", "PQS", "PRS"]]
        .mean()
    )
    return monthly


# ---------------------------------------------------------------------------
# Batch computation
# ---------------------------------------------------------------------------

def compute_all_benchmarks(bar_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily volume-weighted PES, PPI, PQS, PRS from a bar-level DataFrame.

    Parameters
    ----------
    bar_df : DataFrame
        Required columns: stock_id, date, bar_id, P_k, M_k, P_Ask_k,
        P_Bid_k, D_k, V_k, M_k5, P_k5.
        M_k5 and P_k5 must be NaN for the last bar of each stock-day.

    Returns
    -------
    DataFrame
        MultiIndex (stock_id, date), columns [PES, PPI, PQS, PRS].
        All values expressed as decimals (e.g. 0.0147 = 1.47 %).
    """
    df = bar_df.copy()

    df["PES_k"] = [
        compute_bar_pes(row.P_k, row.M_k, row.D_k)
        for row in df.itertuples(index=False)
    ]
    df["PPI_k"] = [
        compute_bar_ppi(row.M_k, row.M_k5, row.D_k)
        for row in df.itertuples(index=False)
    ]
    df["PQS_k"] = [
        compute_bar_pqs(row.P_Ask_k, row.P_Bid_k)
        for row in df.itertuples(index=False)
    ]
    df["PRS_k"] = [
        compute_bar_prs(row.P_k5, row.M_k, row.D_k)
        for row in df.itertuples(index=False)
    ]

    records = []
    for (sid, date), grp in df.groupby(["stock_id", "date"]):
        vols = grp["V_k"].values
        records.append({
            "stock_id": sid,
            "date": date,
            "PES": aggregate_daily_vw(grp["PES_k"].values, vols),
            "PPI": aggregate_daily_vw(grp["PPI_k"].values, vols),
            "PQS": aggregate_daily_vw(grp["PQS_k"].values, vols),
            "PRS": aggregate_daily_vw(grp["PRS_k"].values, vols),
        })

    out = pd.DataFrame(records).set_index(["stock_id", "date"])
    return out
