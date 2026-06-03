"""
Low-frequency liquidity proxies for WSE research.

Daily formulas (all proportional, expressed as decimals):
  CQS  = 2 * (Ask - Bid) / (Ask + Bid)        close quoted spread
  HLR  = 2 * (H - L) / (H + L)                high-low range
  CSA  = Corwin-Schultz (2012) alpha estimator, overnight-adjusted, floored at 0

CQS tracks PQS very closely (same construct, different sampling frequency).
HLR has moderate correlation with benchmarks.
CSA is the noisiest daily estimator; a meaningful fraction of raw values are
negative and are floored to zero per the Corwin-Schultz convention.

References
----------
Corwin, S. A., & Schultz, P. (2012). A simple way to estimate bid-ask spreads
from daily high and low prices. Journal of Finance, 67(2), 719–760.
"""

import numpy as np
import pandas as pd

# Corwin-Schultz constant: k = 3 - 2*sqrt(2)
_K = 3.0 - 2.0 * np.sqrt(2.0)   # ≈ 0.17157


# ---------------------------------------------------------------------------
# Scalar proxy functions
# ---------------------------------------------------------------------------

def compute_cqs(P_Ask: float, P_Bid: float) -> float:
    """
    Close Quoted Spread (proportional).

    CQS = 2 * (Ask - Bid) / (Ask + Bid)

    Returns np.nan if Ask <= Bid or either price is non-positive.
    """
    if P_Ask <= 0 or P_Bid <= 0 or P_Ask <= P_Bid:
        return np.nan
    return 2.0 * (P_Ask - P_Bid) / (P_Ask + P_Bid)


def compute_hlr(H: float, L: float) -> float:
    """
    High-Low Range (proportional).

    HLR = 2 * (H - L) / (H + L)

    Returns np.nan if H < L or L is non-positive.
    """
    if L <= 0 or H < L:
        return np.nan
    return 2.0 * (H - L) / (H + L)


def _compute_csa_raw(
    H_t: float, L_t: float,
    H_t1: float, L_t1: float,
    Open_t1: float, Close_t: float,
) -> float:
    """
    Raw (unfloored) Corwin-Schultz alpha spread estimate.

    Parameters
    ----------
    H_t, L_t       : High / Low of day t (previous day).
    H_t1, L_t1     : High / Low of day t+1 (current day).
    Open_t1        : Opening price of day t+1.
    Close_t        : Closing price of day t.

    Returns np.nan for invalid inputs.
    """
    if any(v <= 0 or np.isnan(v) for v in [H_t, L_t, H_t1, L_t1, Open_t1, Close_t]):
        return np.nan
    if H_t < L_t or H_t1 < L_t1:
        return np.nan

    # Overnight scaling: map day-t prices to day-t+1 price level
    r_overnight = Open_t1 / Close_t
    H_adj = H_t * r_overnight
    L_adj = L_t * r_overnight

    # beta = sum of squared intraday log ranges for both days
    beta = (np.log(H_adj / L_adj)) ** 2 + (np.log(H_t1 / L_t1)) ** 2

    # gamma = squared two-day log range
    two_day_high = max(H_adj, H_t1)
    two_day_low = min(L_adj, L_t1)
    if two_day_low <= 0 or two_day_high <= two_day_low:
        return np.nan
    gamma = (np.log(two_day_high / two_day_low)) ** 2

    # Corwin-Schultz alpha
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)

    # Proportional spread estimate
    csa_raw = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return csa_raw


def compute_csa(
    H_t: float, L_t: float,
    H_t1: float, L_t1: float,
    Open_t1: float, Close_t: float,
) -> float:
    """
    Corwin-Schultz Alpha spread estimate with overnight adjustment.

    Returns max(CSA_raw, 0): negative estimates are floored at zero per the
    Corwin & Schultz (2012) convention.
    """
    raw = _compute_csa_raw(H_t, L_t, H_t1, L_t1, Open_t1, Close_t)
    if np.isnan(raw):
        return np.nan
    return max(raw, 0.0)


# ---------------------------------------------------------------------------
# Batch computation
# ---------------------------------------------------------------------------

def compute_all_proxies(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily CQS, HLR, and CSA from a daily OHLCV + bid/ask DataFrame.

    Parameters
    ----------
    daily_df : DataFrame
        MultiIndex (stock_id, date) with columns:
        Open, High, Low, Close, Volume, P_Ask, P_Bid.
        Dates must be sorted within each stock group.

    Returns
    -------
    DataFrame
        MultiIndex (stock_id, date), columns [CQS, HLR, CSA].
        First trading day per stock has CSA = NaN (no prior-day data).
    """
    results = []

    for sid, grp in daily_df.groupby(level="stock_id", sort=True):
        grp = grp.sort_index(level="date")

        # Extract arrays for vectorised ops
        opens = grp["Open"].values.astype(float)
        highs = grp["High"].values.astype(float)
        lows = grp["Low"].values.astype(float)
        closes = grp["Close"].values.astype(float)
        asks = grp["P_Ask"].values.astype(float)
        bids = grp["P_Bid"].values.astype(float)
        dates = grp.index.get_level_values("date")
        n = len(grp)

        cqs_vals = np.array([compute_cqs(asks[i], bids[i]) for i in range(n)])
        hlr_vals = np.array([compute_hlr(highs[i], lows[i]) for i in range(n)])

        csa_vals = np.full(n, np.nan)
        for i in range(1, n):
            csa_vals[i] = compute_csa(
                H_t=highs[i - 1], L_t=lows[i - 1],
                H_t1=highs[i], L_t1=lows[i],
                Open_t1=opens[i], Close_t=closes[i - 1],
            )

        for i in range(n):
            results.append({
                "stock_id": sid,
                "date": dates[i],
                "CQS": cqs_vals[i],
                "HLR": hlr_vals[i],
                "CSA": csa_vals[i],
            })

    out = pd.DataFrame(results).set_index(["stock_id", "date"])
    return out


def aggregate_monthly(daily_proxy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse daily proxy DataFrame to calendar-month simple averages.

    Parameters
    ----------
    daily_proxy_df : DataFrame
        MultiIndex (stock_id, date), columns [CQS, HLR, CSA].

    Returns
    -------
    DataFrame
        MultiIndex (stock_id, year_month), where year_month is a
        (year, month) tuple, columns [CQS, HLR, CSA].
    """
    df = daily_proxy_df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].apply(lambda d: (d.year, d.month))
    monthly = (
        df.groupby(["stock_id", "year_month"])[["CQS", "HLR", "CSA"]]
        .mean()
    )
    return monthly


def report_negative_csa_fraction(daily_df: pd.DataFrame) -> float:
    """
    Fraction of raw (unfloored) CSA estimates that are negative.

    Parameters
    ----------
    daily_df : DataFrame
        MultiIndex (stock_id, date) with columns Open, High, Low, Close,
        P_Ask, P_Bid.  Same format accepted by compute_all_proxies.

    Returns
    -------
    float
        Fraction in [0, 1].  NaN inputs are excluded from both numerator
        and denominator.
    """
    raw_values = []

    for sid, grp in daily_df.groupby(level="stock_id", sort=True):
        grp = grp.sort_index(level="date")
        opens = grp["Open"].values.astype(float)
        highs = grp["High"].values.astype(float)
        lows = grp["Low"].values.astype(float)
        closes = grp["Close"].values.astype(float)
        n = len(grp)

        for i in range(1, n):
            raw = _compute_csa_raw(
                H_t=highs[i - 1], L_t=lows[i - 1],
                H_t1=highs[i], L_t1=lows[i],
                Open_t1=opens[i], Close_t=closes[i - 1],
            )
            raw_values.append(raw)

    arr = np.array(raw_values, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.nan
    return float(np.mean(valid < 0))
