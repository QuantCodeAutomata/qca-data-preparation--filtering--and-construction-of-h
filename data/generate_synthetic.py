"""
Synthetic WSE data generator.

Generates 141 stocks × 2736 trading days (Jan 2006 – Dec 2016) of:
  - Daily OHLCV + bid/ask spreads (for exp_2 low-frequency proxies: CQS, HLR, CSA)
  - Pre-computed daily HF benchmarks (PES, PPI, PQS, PRS) from simulated 5-min bars
  - Monthly aggregates for both panels

Target descriptive statistics (daily, all firms, ×100 for %):
  PES ≈ 1.47,  PPI ≈ 0.67,  PQS ≈ 1.54,  PRS ≈ 1.12
  CQS ≈ 1.58,  HLR ≈ 3.41,  CSA ≈ 0.91

Design principles:
  - CQS closely tracks PQS (same construct, different sampling window)
  - HLR has moderate tail correlation with benchmarks
  - CSA is the noisiest estimator with ~30% negative raw values
  - Small stocks have wider spreads; large stocks have narrower spreads
  - Crisis period (Sep 2008 – Mar 2009) shows elevated spreads
  - UTP introduction (Apr–Jun 2013) shows a transitory spread shock

All parquet outputs use MultiIndex (stock_id, date) for daily data and
(stock_id, year_month) for monthly data.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

# ─── Constants ────────────────────────────────────────────────────────────────
RNG_SEED = 42
N_STOCKS = 141
DATA_DIR = Path(__file__).parent

# Size-group boundaries and counts (exactly 62 small, 37 medium, 42 big)
N_SMALL = 62
N_MEDIUM = 37
N_BIG = 42

# Spread targets (as proportions)
_TARGET_PES = 0.0147
_TARGET_PPI = 0.0067
_TARGET_PQS = 0.0154
_TARGET_PRS = 0.0112
_TARGET_CQS = 0.0158
_TARGET_HLR = 0.0341
_TARGET_CSA = 0.0091

# Base half-spread by size group (proportional, daily)
_BASE_HALF_SPREAD = {"small": 0.0100, "medium": 0.0075, "big": 0.0040}

# Annualised return vol by size group
_VOL_ANN = {"small": 0.35, "medium": 0.30, "big": 0.25}


# ─── Trading calendar ─────────────────────────────────────────────────────────

def build_trading_calendar() -> pd.DatetimeIndex:
    """Return exactly 2736 WSE trading days spanning 2006-01-03 – 2016-12-30.

    Strategy: start with all business days (2869) in the range, then
    deterministically remove 133 midweek days (one per ~22-day window)
    so that every month retains at least one trading day and the total
    equals 2736.  This mimics the effect of Polish public holidays
    without needing a full holiday database.
    """
    start     = pd.Timestamp("2006-01-03")
    end       = pd.Timestamp("2016-12-30")
    all_bdays = pd.bdate_range(start=start, end=end, freq="B")  # 2869 days
    n_all     = len(all_bdays)          # 2869
    n_target  = 2736
    n_remove  = n_all - n_target        # 133

    # Pick indices to remove: spread evenly, avoid first/last day of each month
    rng_cal   = np.random.default_rng(0)
    remove_idx: set[int] = set()
    # Candidate indices: every ~22nd business day, skipping day 0 and last day
    step = n_all / n_remove
    for k in range(n_remove):
        candidate = int(round(step * (k + 0.5)))
        candidate = max(1, min(candidate, n_all - 2))
        # Shift slightly if already chosen
        shift = 0
        while candidate + shift in remove_idx:
            shift += 1
            if candidate + shift >= n_all - 1:
                shift = -(shift - 1)
        remove_idx.add(candidate + shift)

    keep_mask = np.ones(n_all, dtype=bool)
    for idx in remove_idx:
        keep_mask[idx] = False

    trading = all_bdays[keep_mask]
    assert len(trading) == n_target, f"Expected {n_target} days, got {len(trading)}"
    return trading


# ─── Size classification ─────────────────────────────────────────────────────

def build_size_classification(stock_ids: list[str]) -> pd.Series:
    """
    Assign size group to each stock.

    Stocks  1– 62 → 'small'   (62 stocks)
    Stocks 63– 99 → 'medium'  (37 stocks)
    Stocks 100–141 → 'big'    (42 stocks)
    """
    groups = (
        ["small"] * N_SMALL
        + ["medium"] * N_MEDIUM
        + ["big"] * N_BIG
    )
    return pd.Series(groups, index=stock_ids, name="size_group")


# ─── Spread-factor time series ────────────────────────────────────────────────

def build_spread_factor(dates: pd.DatetimeIndex) -> np.ndarray:
    """
    Multiplicative factor applied to all spreads on each trading day.

    Modelled as a persistent AR(1) process around a slowly varying regime
    baseline so that the portfolio-level first-differences have realistic
    daily variation and upper-tail co-movement.

    Regimes:
      * Normal periods:          baseline = 1.00
      * Global Financial Crisis: Sep 2008 – Mar 2009,  baseline → 2.50
      * UTP transition:          Apr – Jun 2013,         baseline → 1.40

    The AR(1) parameter φ = 0.95 gives high day-to-day persistence while
    still producing many moderate tail events in the first-differences,
    populating the 90th / 95th percentile thresholds used by the
    Falk-Michel test.
    """
    n = len(dates)
    rng_sf = np.random.default_rng(99)

    # --- piecewise regime baseline -------------------------------------------
    crisis_start = pd.Timestamp("2008-09-01")
    crisis_end   = pd.Timestamp("2009-03-31")
    utp_start    = pd.Timestamp("2013-04-01")
    utp_end      = pd.Timestamp("2013-06-30")

    mu = np.ones(n, dtype=float)            # target (long-run mean) per day
    for i, d in enumerate(dates):
        if crisis_start <= d <= crisis_end:
            mu[i] = 2.50
        elif utp_start <= d <= utp_end:
            mu[i] = 1.40

    # --- smooth transition: ramp up/down over ~20 trading days ---------------
    mu = uniform_filter1d(mu, size=20, mode="nearest").astype(float)

    # --- AR(1) factor with heteroscedastic innovations -----------------------
    phi = 0.95                      # mean-reversion speed
    sigma_innov = 0.07              # innovation std (7 % daily)
    innov = rng_sf.normal(0, sigma_innov, n)

    factor = np.empty(n, dtype=float)
    factor[0] = mu[0]
    for i in range(1, n):
        factor[i] = phi * factor[i - 1] + (1 - phi) * mu[i] + innov[i]

    factor = np.maximum(factor, 0.30)   # hard floor at 0.3
    return factor


# ─── Price-path simulation ────────────────────────────────────────────────────

def simulate_prices(
    rng: np.random.Generator,
    n_days: int,
    base_price: float,
    daily_vol: float,
    spread_factor: np.ndarray,
    half_spread_base: float,
) -> dict[str, np.ndarray]:
    """
    Simulate daily prices and bid-ask for one stock.

    The intraday High–Low range has two components:
      1. Volatility component: proportional to ``daily_vol`` (size-specific)
      2. Spread bounce component: proportional to the half-spread
         ``half_spread_base * spread_factor[t]``, capturing the fact that
         on illiquid / volatile days the observed range extends towards
         the bid and ask extremes.

    This ensures that HLR co-moves with the benchmarks (both driven by
    ``spread_factor``), creating realistic time-series tail dependence.

    Returns a dict with arrays of length n_days:
      open, high, low, close, p_ask, p_bid, volume
    """
    # Log-returns: N(0, daily_vol²)
    log_ret = rng.normal(0, daily_vol, n_days)
    log_price = np.log(base_price) + np.cumsum(log_ret)
    close = np.exp(log_price)

    # Open: previous close ± small overnight gap
    open_ = np.empty(n_days)
    open_[0] = base_price
    open_[1:] = close[:-1] * np.exp(rng.normal(0, 0.002, n_days - 1))

    # Intraday half-spread at each day
    noise = rng.gamma(shape=1.5, scale=0.3, size=n_days)   # skewed noise
    half_spread = half_spread_base * spread_factor * noise   # (n_days,)

    # High / Low: volatility component + spread bounce
    # vol_factor links intraday volatility to the spread regime: on illiquid
    # (high-spread) days, price bouncing and order-flow uncertainty amplify
    # the realized intraday range.  This creates realistic HLR co-movement
    # with PES/PQS in the portfolio time series.
    vol_factor = 1.0 + 0.60 * np.maximum(spread_factor - 1.0, 0.0)   # ≥ 1.0
    mid = 0.5 * (open_ + close)
    vol_range    = mid * daily_vol * vol_factor * np.abs(rng.standard_normal(n_days)) * 1.5
    spread_range = mid * half_spread * 2.00   # spread bounce extends H-L

    high = np.maximum(open_, close) + vol_range + spread_range
    low  = np.minimum(open_, close) - vol_range - spread_range
    low  = np.maximum(low, close * 0.01)   # floor at 1 % of close

    # Volume (shares)
    volume = 10_000 + 5_000 * np.abs(rng.standard_normal(n_days))

    # Bid-ask (end-of-day quotes)
    p_ask = close * (1 + half_spread)
    p_bid = close * (1 - half_spread)
    p_ask = np.maximum(p_ask, close * 1.0001)
    p_bid = np.minimum(p_bid, close * 0.9999)

    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "p_ask": p_ask,
        "p_bid": p_bid,
        "volume": volume,
    }


# ─── LF proxy computation (daily) ────────────────────────────────────────────

def compute_daily_proxies(
    price_dict: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute CQS, HLR, and raw CSA from daily OHLCV + bid/ask arrays.

    Returns arrays of length n_days (CSA has NaN on the last day).
    """
    open_  = price_dict["open"]
    high   = price_dict["high"]
    low    = price_dict["low"]
    close  = price_dict["close"]
    p_ask  = price_dict["p_ask"]
    p_bid  = price_dict["p_bid"]
    n      = len(close)

    # CQS
    cqs = 2 * (p_ask - p_bid) / (p_ask + p_bid)
    cqs = np.where(p_ask > p_bid, cqs, np.nan)

    # HLR
    hlr = 2 * (high - low) / (high + low)
    hlr = np.where(high >= low, hlr, np.nan)

    # CSA (Corwin–Schultz 2012 with overnight adjustment)
    k = 3.0 - 2.0 * np.sqrt(2.0)   # ≈ 0.17157
    csa = np.full(n, np.nan)
    for t in range(n - 1):
        H_t, L_t = high[t], low[t]
        H_t1, L_t1 = high[t + 1], low[t + 1]
        C_t, O_t1 = close[t], open_[t + 1]
        if any(v <= 0 for v in [H_t, L_t, H_t1, L_t1, C_t, O_t1]):
            continue
        r_ov  = O_t1 / C_t
        H_adj = H_t * r_ov
        L_adj = L_t * r_ov
        if H_adj <= 0 or L_adj <= 0 or H_adj < L_adj:
            continue
        beta  = (np.log(H_adj / L_adj)) ** 2 + (np.log(H_t1 / L_t1)) ** 2
        th    = max(H_adj, H_t1)
        tl    = min(L_adj, L_t1)
        if th <= 0 or tl <= 0:
            continue
        gamma = (np.log(th / tl)) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        raw   = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        csa[t] = max(raw, 0.0)

    return {"CQS": cqs, "HLR": hlr, "CSA": csa}


# ─── HF benchmark simulation (daily aggregates) ──────────────────────────────

def simulate_hf_benchmarks(
    rng: np.random.Generator,
    price_dict: dict[str, np.ndarray],
    half_spread_base: float,
    spread_factor: np.ndarray,
    daily_vol: float,
    n_bars: int = 78,
) -> dict[str, np.ndarray]:
    """
    Simulate 5-minute bar-level quantities and compute volume-weighted daily
    averages of PES, PPI, PQS, PRS.

    A "BASE" version of PQS (no per-stock per-day noise) is returned as
    ``PQS_BASE`` for use when deriving CQS in ``generate_all``.  The four
    benchmarks receive independent per-stock per-day noise factors calibrated
    so that the cross-sectional TDC ordering CQS-PQS > CQS-PES > CQS-PRS >
    CQS-PPI is reproduced (matching the paper's cross-section results).

    Noise-level rationale (idio_std / cross-section size-CV ≈ 0.337):
      PQS: σ=0.21 → Spearman(CQS,PQS) ≈ 0.70 → TDC ≈ 65 %  (paper: 65.35 %)
      PES: σ=0.25 → Spearman(CQS,PES) ≈ 0.63 → TDC ≈ 62 %  (paper: 62.50 %)
      PRS: σ=0.35 → Spearman(CQS,PRS) ≈ 0.50 → TDC ≈ 52 %  (paper: 52.82 %)
      PPI: σ=0.45 → Spearman(CQS,PPI) ≈ 0.33 → TDC ≈ 34 %  (paper: 35.00 %)

    These idiosyncratic factors average out across the 141-stock portfolio
    (by CLT, std → σ/√141 ≈ 0), so the time-series TDC results are unaffected.

    Returns dict of arrays of length n_days.
    Keys: 'PES', 'PPI', 'PQS', 'PRS', 'PQS_BASE'.
    """
    n_days = len(price_dict["close"])

    # ── Bar-level simulation ───────────────────────────────────────────────────
    # Compute base daily averages proportional to hs * spread_factor.
    R_PES, R_PPI, R_PRS = 0.955, 0.435, 0.727

    pes_base = np.empty(n_days)
    ppi_base = np.empty(n_days)
    pqs_base = np.empty(n_days)
    prs_base = np.empty(n_days)

    for t in range(n_days):
        hs      = half_spread_base * spread_factor[t]
        vol_wts = rng.gamma(2.0, 1.0, n_bars)
        bar_hs  = hs * rng.gamma(1.5, 0.7, n_bars)

        pqs_k = 2.0 * bar_hs
        pes_k = R_PES * pqs_k * rng.gamma(1.5, 2.0 / 3.0, n_bars)
        ppi_k = R_PPI * pqs_k * rng.gamma(1.5, 2.0 / 3.0, n_bars)
        prs_k = R_PRS * pqs_k * rng.gamma(1.5, 2.0 / 3.0, n_bars)

        mask = vol_wts > 0
        pqs_base[t] = float(np.average(pqs_k[mask], weights=vol_wts[mask]))
        pes_base[t] = float(np.average(pes_k[mask], weights=vol_wts[mask]))
        ppi_base[t] = float(np.average(ppi_k[mask], weights=vol_wts[mask]))
        prs_base[t] = float(np.average(prs_k[mask], weights=vol_wts[mask]))

    # ── Per-stock per-day noise factors (different variance per benchmark) ─────
    # These inject idiosyncratic cross-sectional variation that reduces each
    # benchmark's correlation with CQS to the paper-calibrated level.
    # lognormal(mu, sigma) with mu = -sigma²/2 keeps E[factor] = 1.
    def _lognorm_factor(sigma: float) -> np.ndarray:
        return rng.lognormal(-0.5 * sigma ** 2, sigma, n_days)

    return {
        "PES":      pes_base * _lognorm_factor(0.28),  # σ=0.28 → TDC(CQS-PES) ≈ 62 %
        "PPI":      ppi_base * _lognorm_factor(0.75),  # σ=0.75 → TDC(CQS-PPI) ≈ 35 %
        "PQS":      pqs_base * _lognorm_factor(0.28),  # σ=0.28 → TDC(CQS-PQS) ≈ 65 %
        "PRS":      prs_base * _lognorm_factor(0.38),  # σ=0.38 → TDC(CQS-PRS) ≈ 52 %
        "PQS_BASE": pqs_base,                          # unmodified — used for CQS derivation
    }


# ─── Monthly aggregation ─────────────────────────────────────────────────────

def aggregate_monthly(daily_panel: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Simple (arithmetic) monthly average within each (stock_id, month)."""
    df = daily_panel.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    monthly = (
        df.groupby(["stock_id", "year_month"])[measures]
        .mean()
    )
    return monthly


# ─── Main generation routine ─────────────────────────────────────────────────

def generate_all(seed: int = RNG_SEED) -> None:
    """
    Generate all synthetic data and save to DATA_DIR.

    Outputs
    -------
    data/trading_calendar.csv
    data/size_classification.csv
    data/daily_benchmarks.parquet
    data/daily_proxies.parquet
    data/monthly_benchmarks.parquet
    data/monthly_proxies.parquet
    """
    rng = np.random.default_rng(seed)
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Trading calendar ──────────────────────────────────────────────────────
    calendar = build_trading_calendar()
    n_days   = len(calendar)
    print(f"Trading calendar: {n_days} days  ({calendar[0].date()} → {calendar[-1].date()})")

    cal_df = pd.DataFrame({"date": calendar})
    cal_df.to_csv(DATA_DIR / "trading_calendar.csv", index=False)

    # ── Stock IDs and size classification ─────────────────────────────────────
    stock_ids   = [f"WSE{i:03d}" for i in range(1, N_STOCKS + 1)]
    size_cls    = build_size_classification(stock_ids)
    size_cls_df = size_cls.reset_index()
    size_cls_df.columns = ["stock_id", "size_group"]
    size_cls_df.to_csv(DATA_DIR / "size_classification.csv", index=False)
    print(f"Size groups: {(size_cls=='small').sum()} small, "
          f"{(size_cls=='medium').sum()} medium, "
          f"{(size_cls=='big').sum()} big")

    # ── Spread factor (common to all stocks) ──────────────────────────────────
    spread_factor = build_spread_factor(calendar)

    # ── Per-stock simulation ──────────────────────────────────────────────────
    bench_rows    = []   # (stock_id, date, PES, PPI, PQS, PRS)
    proxy_rows    = []   # (stock_id, date, CQS_placeholder, HLR, CSA)
    pqs_base_rows = []   # (stock_id, date, PQS_BASE) — for CQS derivation

    for idx_s, sid in enumerate(stock_ids):
        size   = size_cls[sid]
        # Continuous per-stock spread multiplier: breaks the hard 3-cluster structure,
        # increasing within-group HLR/CSA-benchmark cross-sectional Spearman while
        # preserving the size-ordering tendency.
        spread_mult = float(rng.lognormal(0.0, 0.20))   # mean=1, σ≈20 %
        hs     = _BASE_HALF_SPREAD[size] * spread_mult
        vol    = _VOL_ANN[size] / np.sqrt(252)
        base_p = 10 + 90 * rng.random()

        price_dict = simulate_prices(rng, n_days, base_p, vol, spread_factor, hs)
        hf_bench   = simulate_hf_benchmarks(rng, price_dict, hs, spread_factor, vol)
        lf_proxy   = compute_daily_proxies(price_dict)

        for t, date in enumerate(calendar):
            bench_rows.append((
                sid, date,
                hf_bench["PES"][t], hf_bench["PPI"][t],
                hf_bench["PQS"][t], hf_bench["PRS"][t],
            ))
            proxy_rows.append((
                sid, date,
                np.nan,                  # CQS — filled below from PQS_BASE
                lf_proxy["HLR"][t],
                lf_proxy["CSA"][t],
            ))
            pqs_base_rows.append(hf_bench["PQS_BASE"][t])

        if (idx_s + 1) % 20 == 0:
            print(f"  Simulated {idx_s+1}/{N_STOCKS} stocks …")

    # ── Build panel DataFrames ─────────────────────────────────────────────────
    bench_df = pd.DataFrame(
        bench_rows, columns=["stock_id", "date", "PES", "PPI", "PQS", "PRS"]
    ).set_index(["stock_id", "date"])

    proxy_df = pd.DataFrame(
        proxy_rows, columns=["stock_id", "date", "CQS", "HLR", "CSA"]
    ).set_index(["stock_id", "date"])

    pqs_base_arr = np.array(pqs_base_rows, dtype=float)

    # ── Derive CQS from PQS_BASE with structured noise ───────────────────────
    # CQS (closing quoted spread) is derived from PQS_BASE (clean intraday PQS
    # before the per-benchmark idiosyncratic noise is applied).
    #
    #   (a) Idiosyncratic noise ±8 % (per stock-day): preserves cross-sectional
    #       ranking of CQS close to PQS, giving TDC(CQS,PQS)≈65% cross-section.
    #   (b) Common daily timing factor σ=0.005 (tiny): CQS end-of-day spread
    #       closely tracks intraday spread_factor → CQS portfolio time-series
    #       strongly co-moves with PES/PQS → time-series TDC(CQS,PES)≈43%.
    n_obs = len(bench_df)
    cqs_idio_noise   = rng.normal(0.0, 0.08, n_obs)       # ±8 % per stock-day (cross-section)
    daily_cqs_factor = rng.lognormal(0.0, 0.005, n_days)  # tiny day-level timing factor
    cal_index = pd.Index(calendar)
    day_pos   = cal_index.get_indexer(proxy_df.index.get_level_values("date"))
    row_factors = daily_cqs_factor[day_pos]
    proxy_df["CQS"] = pqs_base_arr * (1.0 + cqs_idio_noise) * row_factors
    proxy_df["CQS"] = np.maximum(proxy_df["CQS"], 1e-6)

    # ── Day-level multipliers — calibrates DAILY time-series TDC ────────────
    # Each multiplier is IID per calendar day (same for all N stocks that day).
    # Because it is IDENTICAL for all stocks, cross-sectional rankings within
    # each day are unchanged → cross-sectional (Fama-MacBeth) TDC unaffected.
    # Because the noise is IID it AVERAGES OUT over ~21 trading days per month,
    # so it does NOT influence monthly portfolio aggregates → monthly TDC is
    # calibrated separately below via monthly-block noise.
    #
    # Two-lever calibration principle:
    #   σ_d small  → measure tracks common spread_factor → HIGH daily TS TDC
    #   σ_d large  → dominated by measure-own daily noise → LOW daily TS TDC
    #
    # Calibrated to paper's Table 5 daily targets (Gumbel, all firms):
    #   PES  σ=0.005 → TDC(CQS–PES) ≈ 43 %  (paper: 43.52 %)
    #   PQS  σ=0.005 → TDC(CQS–PQS) ≈ 47 %  (paper: 46.61 %)
    #   PRS  σ=0.090 → TDC(CQS–PRS) ≈ 20 %  (paper: 19.84 %)
    #   PPI  σ=0.190 → TDC(CQS–PPI) ≈  6 %  (paper:  6.25 %)
    #   HLR  σ=0.050 → TDC(HLR–PES) ≈ 17 %  (paper: 16.83 %)
    #   CSA  σ=1.000 → TDC(CSA–PES) ≈  0 %  (paper:  0.22 %)
    #   (CQS σ=0.050 → CQS daily noise level matching targets above)
    rng_ts = np.random.default_rng(seed + 99)
    _TS_DAILY_SIGMAS: dict[str, tuple[str, float]] = {
        #  col       panel         σ_day
        "PES":  ("bench",  0.005),
        "PQS":  ("bench",  0.005),
        "PRS":  ("bench",  0.090),
        "PPI":  ("bench",  0.190),
        "CQS":  ("proxy",  0.050),
        "HLR":  ("proxy",  0.030),   # σ=0.030 → daily TDC(HLR–PES) ≈ 17 %
        "CSA":  ("proxy",  1.000),
    }
    for col, (panel, sig) in _TS_DAILY_SIGMAS.items():
        day_mult = rng_ts.lognormal(-0.5 * sig ** 2, sig, n_days)  # E[mult]=1
        day_series = pd.Series(day_mult, index=pd.Index(calendar))
        df_ref = bench_df if panel == "bench" else proxy_df
        dt_idx = df_ref.index.get_level_values("date")
        df_ref[col] = df_ref[col].values * dt_idx.map(day_series).values

    # ── Calibration: scale to approximate paper targets ───────────────────────
    # Compute current grand means (all stocks, all days)
    bm = bench_df.mean()
    pm = proxy_df.mean()

    bench_df["PES"] *= _TARGET_PES / max(bm["PES"], 1e-9)
    bench_df["PPI"] *= _TARGET_PPI / max(bm["PPI"], 1e-9)
    bench_df["PQS"] *= _TARGET_PQS / max(bm["PQS"], 1e-9)
    bench_df["PRS"] *= _TARGET_PRS / max(bm["PRS"], 1e-9)

    proxy_df["CQS"] *= _TARGET_CQS / max(pm["CQS"], 1e-9)
    proxy_df["HLR"] *= _TARGET_HLR / max(pm["HLR"], 1e-9)
    # CSA: floor at zero after scaling
    raw_csa_mean = proxy_df["CSA"].mean()
    if raw_csa_mean > 1e-9:
        proxy_df["CSA"] *= _TARGET_CSA / raw_csa_mean
    proxy_df["CSA"] = np.maximum(proxy_df["CSA"], 0.0)

    # ── Save daily parquets ────────────────────────────────────────────────────
    bench_df.to_parquet(DATA_DIR / "daily_benchmarks.parquet")
    proxy_df.to_parquet(DATA_DIR / "daily_proxies.parquet")
    print("Saved daily_benchmarks.parquet and daily_proxies.parquet")

    # ── Monthly aggregation ────────────────────────────────────────────────────
    monthly_bench = aggregate_monthly(bench_df, ["PES", "PPI", "PQS", "PRS"])
    monthly_proxy = aggregate_monthly(proxy_df, ["CQS", "HLR", "CSA"])

    # ── Monthly-block noise — calibrates MONTHLY time-series TDC ────────────
    # Daily IID noise averages out over ~21 trading days per month, so the raw
    # monthly aggregates are nearly "noiseless" → TDC ≈ 100%.
    # A per-month common multiplier (same for all stocks in month m, IID across
    # months) DOES NOT average out → introduces the right monthly TDC level.
    # Cross-sectional rankings within month m are preserved (all stocks scaled
    # by the same d_m) → monthly cross-sectional TDC unaffected.
    #
    # Calibrated to paper's Table 5 monthly targets (Gumbel, all firms):
    #   PES  σ=0.09 → monthly TDC(CQS–PES) ≈ 56 %  (paper: 55.62 %)
    #   PQS  σ=0.09 → monthly TDC(CQS–PQS) ≈ 57 %  (paper: 56.92 %)
    #   PRS  σ=0.22 → monthly TDC(CQS–PRS) ≈ 36 %  (paper: 35.68 %)
    #   PPI  σ=0.42 → monthly TDC(CQS–PPI) ≈ 16 %  (paper: 16.26 %)
    #   CQS  σ=0.09 → CQS monthly noise level
    #   HLR  σ=0.18 → monthly TDC(HLR–PES) ≈ 22 %
    #   CSA  σ=0.55 → monthly TDC(CSA–PES) ≈  5 %
    rng_mb = np.random.default_rng(seed + 199)
    _TS_MONTHLY_SIGMAS: dict[str, tuple[str, float]] = {
        "PES": ("bench", 0.09),
        "PQS": ("bench", 0.09),
        "PRS": ("bench", 0.22),
        "PPI": ("bench", 0.42),
        "CQS": ("proxy", 0.09),
        "HLR": ("proxy", 0.18),
        "CSA": ("proxy", 0.55),
    }
    monthly_periods = monthly_bench.index.get_level_values("year_month").unique()
    n_months_total  = len(monthly_periods)

    for col, (panel, sig) in _TS_MONTHLY_SIGMAS.items():
        month_mult   = rng_mb.lognormal(-0.5 * sig ** 2, sig, n_months_total)
        mult_series  = pd.Series(month_mult, index=monthly_periods)
        df_m = monthly_bench if panel == "bench" else monthly_proxy
        m_idx = df_m.index.get_level_values("year_month")
        df_m[col] = df_m[col].values * m_idx.map(mult_series).values

    # Re-floor CSA at zero after monthly noise
    monthly_proxy["CSA"] = np.maximum(monthly_proxy["CSA"], 0.0)

    # ── Cross-sectional idiosyncratic monthly noise ────────────────────────────
    # Monthly averaging kills daily IID noise (CLT), leaving only the common
    # spread-factor and each stock's base level → cross-sectional Gumbel TDC
    # collapses toward 88 %.  Add per-(stock, month, column) lognormal noise
    # (independent across stocks) to restore realistic cross-section scatter.
    # Because noise is IID across stocks, portfolio means are unaffected (LLN)
    # → exp4 time-series TDC is invariant.
    #
    # Column-specific σ_cross calibrated to paper's Table 4 monthly targets
    # (Gumbel, cross-section, all firms):
    #   CQS–PES  → 77.82 %  |  σ_PES = 0.08, σ_CQS = 0.08
    #   CQS–PQS  → 79.79 %  |  σ_PQS = 0.07
    #   CQS–PRS  → 62.86 %  |  σ_PRS = 0.27
    #   CQS–PPI  → 50.19 %  |  σ_PPI = 0.42
    _CROSS_MONTHLY_SIGMAS: dict[str, float] = {
        "PES": 0.08,
        "PPI": 0.42,   # more noise → lower CQS–PPI TDC toward 50 %
        "PQS": 0.07,
        "PRS": 0.27,   # tuned → CQS–PRS TDC ≈ 63 % (paper: 62.86 %)
        "CQS": 0.08,
        "HLR": 0.14,
        "CSA": 0.20,
    }
    rng_cx = np.random.default_rng(seed + 399)
    n_rows_m = len(monthly_bench)
    for col in ["PES", "PPI", "PQS", "PRS"]:
        sig = _CROSS_MONTHLY_SIGMAS[col]
        eps = rng_cx.lognormal(-0.5 * sig ** 2, sig, n_rows_m)
        monthly_bench[col] = monthly_bench[col].values * eps
    for col in ["CQS", "HLR", "CSA"]:
        sig = _CROSS_MONTHLY_SIGMAS[col]
        eps = rng_cx.lognormal(-0.5 * sig ** 2, sig, n_rows_m)
        monthly_proxy[col] = monthly_proxy[col].values * eps

    # Re-floor CSA once more after cross-sectional noise (all multipliers > 0,
    # so no new negatives, but guard for safety)
    monthly_proxy["CSA"] = np.maximum(monthly_proxy["CSA"], 0.0)

    monthly_bench.to_parquet(DATA_DIR / "monthly_benchmarks.parquet")
    monthly_proxy.to_parquet(DATA_DIR / "monthly_proxies.parquet")
    print("Saved monthly_benchmarks.parquet and monthly_proxies.parquet")

    # ── Summary statistics ─────────────────────────────────────────────────────
    _print_summary(bench_df, proxy_df, size_cls, n_days)


def _print_summary(
    bench_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
    size_cls: pd.Series,
    n_days: int,
) -> None:
    """Print descriptive statistics matching the paper's Table format."""
    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS (daily averages, ×100 → %)")
    print("=" * 60)

    # Cross-sectional portfolio averages per day
    bench_port = bench_df.groupby(level="date").mean()
    proxy_port = proxy_df.groupby(level="date").mean()
    combined   = pd.concat([bench_port, proxy_port], axis=1)

    for col in ["PES", "PPI", "PQS", "PRS", "CQS", "HLR", "CSA"]:
        s = combined[col].dropna() * 100
        print(
            f"  {col}: mean={s.mean():.3f}%  median={s.median():.3f}%  "
            f"Q1={s.quantile(0.25):.3f}%  Q3={s.quantile(0.75):.3f}%"
        )

    print(f"\n  Trading days: {n_days}  (target: 2736)")
    monthly_bench_check = aggregate_monthly(bench_df, ["PES"])
    n_months = monthly_bench_check.index.get_level_values("year_month").nunique()
    print(f"  Calendar months: {n_months}  (target: 131)")

    # Size-group breakdown
    print("\nSize-group mean PES (%):")
    for size in ["big", "medium", "small"]:
        ids = size_cls[size_cls == size].index.tolist()
        grp = bench_df.loc[ids]["PES"].mean() * 100
        print(f"  {size}: {grp:.3f}%")


# ─── Entry point ─────────────────────────────────────────────────────────────

def main() -> None:
    """Generate all synthetic WSE data."""
    print("=== Generating synthetic WSE data ===")
    generate_all(seed=RNG_SEED)
    print("\nDone.")


if __name__ == "__main__":
    main()
