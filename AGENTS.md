# Repository Knowledge: WSE Liquidity Measures

## Project Overview
Quantitative finance research repository studying liquidity on the Warsaw Stock Exchange (WSE).
The project computes and compares high-frequency (HF) benchmarks and low-frequency (LF) proxies
for 141 stocks over the period 2006-01-03 to 2016-12-30 (2,736 trading days).

## Liquidity Measures

### High-Frequency Benchmarks (computed from 5-minute bar data)
- **PES** - Price Impact of Effective Spread: 2 * D_k * (ln(P_k) - ln(M_k))
- **PPI** - Price Impact / Permanent Price Impact: 2 * D_k * (ln(M_{k+5}) - ln(M_k))
- **PQS** - Proportional Quoted Spread: 2 * (Ask_k - Bid_k) / (Ask_k + Bid_k)
- **PRS** - Proportional Realized Spread: 2 * D_k * (ln(P_{k+5}) - ln(M_k))

Where D_k is the Lee-Ready trade direction (+1 buy, -1 sell),
P_k is the transaction price, M_k is the midquote.

Target averages: PES~1.47%, PPI~0.67%, PQS~1.54%, PRS~1.12%

### Low-Frequency Proxies (computed from daily OHLCV + bid/ask data)
- **CQS** - Close Quoted Spread: 2 * (Ask - Bid) / (Ask + Bid) at end of day
- **HLR** - High-Low Range: 2 * (H - L) / (H + L)
- **CSA** - Corwin-Schultz Alpha with overnight adjustment

Target averages: CQS~1.58%, HLR~3.41%, CSA~0.91%

## Data Structure

### Synthetic Data (`data/`)
- `daily_benchmarks.parquet`: MultiIndex (stock_id, date), cols [PES, PPI, PQS, PRS]
- `daily_proxies.parquet`: MultiIndex (stock_id, date), cols [CQS, HLR, CSA]
- `monthly_benchmarks.parquet`: MultiIndex (stock_id, year_month), cols [PES, PPI, PQS, PRS]
- `monthly_proxies.parquet`: MultiIndex (stock_id, year_month), cols [CQS, HLR, CSA]
- `size_classification.csv`: columns [stock_id, size_group]
- `trading_calendar.csv`: list of all WSE trading days

### Stock Universe
- 141 stocks: WSE001 to WSE141
- Size groups:
  - **small** (stocks 001-062, n=62): market cap < 50M EUR
  - **medium** (stocks 063-099, n=37): market cap 50-250M EUR
  - **big** (stocks 100-141, n=42): market cap > 250M EUR

### Time Periods
- **SP1**: 2006-01-03 to 2009-08-21 (pre-crisis and crisis)
- **SP2**: 2009-08-24 to 2013-04-12 (post-crisis)
- **SP3**: 2013-04-15 to 2016-12-30 (UTP system period)

### Special Market Events
- **Global Financial Crisis**: 2008-09-01 to 2009-03-31 (vol x 2.5, spread x 2.0)
- **UTP System Launch**: 2013-04-01 to 2013-06-30 (vol x 1.5, spread x 1.3)

## Source Modules (`src/`)

### `trading_calendar.py`
- `TradingCalendar`: WSE trading days, subperiod labelling, month IDs.

### `hf_benchmarks.py`
- Bar-level PES/PPI/PQS/PRS computation.
- Volume-weighted daily aggregation.
- Simple monthly aggregation.

### `lf_proxies.py`
- CQS, HLR, CSA (Corwin-Schultz with overnight adjustment).
- Daily and monthly aggregation.
- Negative CSA fraction reporter.

### `copulas.py`  (new)
Three bivariate copula families with upper tail dependence, implemented from
scratch using numpy/scipy only (no external copulas package).

TDC formulas:
  Gumbel:       lambda_U = 2 - 2^(1/theta),   theta in [1, inf)
  Joe:          lambda_U = 2 - 2^(1/theta),   theta in [1, inf)
  Husler-Reiss: lambda_U = 2 - 2*Phi(1/theta), theta in (0, inf)

Key functions:
- `clip_uniform(u, eps=1e-10)`: clips to [eps, 1-eps].
- `prob_integral_transform(x)`: empirical PIT = rank / (n+1).
- `gumbel_log_density(u, v, theta)`: analytical log-density (verified vs FD).
- `joe_log_density(u, v, theta)`: analytical log-density.
  Formula: (theta-1)*(log p + log q) + (1/theta-2)*log B + log(theta-1+B)
  where B = p^theta + q^theta - (pq)^theta, p=1-u, q=1-v.
  Inner term: (theta-1)*(1 - pq^theta/B) + (1-p^theta)*(1-q^theta)/B
- `husler_reiss_log_density(u, v, theta, h=1e-5)`: via central FD on CDF.
- `_husler_reiss_cdf(u, v, theta)`: CDF with CORRECT sign convention.
  C = exp(-t_u*Phi(a_u) - t_v*Phi(a_v)) where
    a_u = 1/theta + theta/2*log(t_u/t_v)   [each t_i paired with log(t_i/t_j)]
    a_v = 1/theta + theta/2*log(t_v/t_u)
  CRITICAL: a_u uses log(t_u/t_v), NOT log(t_v/t_u). Swapping gives wrong CDF.
- `fit_copula_mle(u, v, copula)`: MLE via 30-point log-scale grid search then
  Brent refinement. Grid search is essential; Brent misses near-boundary optima.
- `falk_michel_test(u, v, threshold_pct=0.90)`: Falk and Michel (2006) test.
  CRITICAL: correct null moments for W ~ Triangular(0,1):
    mu0  = 1.6137  (E[-2*log(W)] analytically derived)
    sig0 = 1.0757  (sqrt(Var[-2*log(W)]) analytically derived)
  Standardisation: z = (NP - mu0*m) / (sig0*sqrt(m))
  The naive z = (NP-m)/sqrt(2m) is systematically biased upward (~3.5 sigma
  for independent data) because E_H0[-2*log(W)] = 1.61, not 1.

### `tdc.py`  (new)
- `build_portfolio_series(df, size_classification)`: converts long-format panel
  DataFrame with MultiIndex (stock_id, date) and measure columns to
  equally-weighted portfolio time series per size group.
  Always includes an 'all' group (all stocks combined).
  Returns {group: {measure: pd.Series(index=dates)}}.
  IMPORTANT: size_classification can be dict or pd.Series, both supported.

### `tdc_cross_section.py`  (new)
Fama-MacBeth cross-sectional TDC analysis (exp_3).
- `run_cross_section_tdc(daily_benchmarks_df, daily_proxies_df, ...)`:
  On each date applies PIT across N stocks, fits copula MLE, averages TDC.
- `compute_spearman_cross_section(...)`: cross-sectional Spearman correlation
  averaged over time by group.

### `tdc_time_series.py`  (new)
Portfolio time-series TDC analysis (exp_4).
- `build_portfolio_series`: re-exported from tdc.py (canonical implementation).
- `run_time_series_tdc(portfolio_series, ...)`: first-differences portfolio
  series, applies PIT over full T time series, fits single copula MLE.
- `run_falk_michel_analysis(portfolio_series, ...)`: Falk-Michel at 90th and
  95th percentiles for all benchmark-proxy-group combinations.

## Cross-Module Import Pattern
Within src/, modules use a try/except relative import pattern:
```python
try:
    from .copulas import ...  # when imported as src.module (tests, typical use)
except ImportError:
    from copulas import ...   # when run directly from src/ directory
```
This supports both `python -m pytest tests/` from project root and
`cd src && python module.py` for direct execution.

## Key Implementation Notes
- All log-return computations use np.log (natural log).
- CSA uses the Corwin & Schultz (2012) estimator; negative raw values are floored to 0.
- Volume-weighted averages require strictly positive volume; use np.nansum.
- Lee-Ready direction: +1 if P_k > M_k, -1 otherwise (zero treated as -1).
- The same underlying spread process drives both HF and LF measures to ensure realistic
  cross-measure correlations: CQS ~ PQS highly; HLR moderately; CSA lowest.
- Intraday bars: 78 five-minute bars per trading day (6.5 h x 12 bars/h = 78).
- Annual trading days assumed: 252.

## Development Patterns
- Use pandas for all data manipulation; pyarrow for parquet I/O.
- Use numpy with seed 42 for all random number generation.
- All monetary quantities are in EUR-equivalent units (prices in arbitrary PLN units).
- Functions that may produce NaN (e.g. CSA, HLR with bad inputs) should return np.nan.
- Keep computation functions pure (no side effects); I/O only in main() or scripts.

## Running the Generator
```bash
cd /workspace/project
python data/generate_synthetic.py
```
Outputs are written to `/workspace/project/data/`.

## Dependencies
- Python 3.8+
- numpy, pandas, pyarrow (for parquet), scipy (optional)
