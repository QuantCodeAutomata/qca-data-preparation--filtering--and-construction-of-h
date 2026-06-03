# WSE Liquidity Measures: HF Benchmarks vs. LF Proxies

Research repository comparing high-frequency (HF) liquidity benchmarks with low-frequency (LF)
proxies on the **Warsaw Stock Exchange (WSE)**, covering 141 stocks over 2006–2016.

## Research Questions

1. How accurately do low-frequency proxies (CQS, HLR, CSA) capture the liquidity
   information contained in high-frequency benchmarks (PES, PPI, PQS, PRS)?
2. Does the accuracy vary across firm size groups (small, medium, big)?
3. Are the relationships stable across the three sub-periods (SP1, SP2, SP3)?

## Liquidity Measures

### High-Frequency Benchmarks (from 5-minute bar data)

| Measure | Full Name | Formula |
|---------|-----------|---------|
| PES | Proportional Effective Spread | `2·D·(ln P − ln M)` |
| PPI | Proportional Price Impact | `2·D·(ln M₊₅ − ln M)` |
| PQS | Proportional Quoted Spread | `2·(Ask − Bid)/(Ask + Bid)` |
| PRS | Proportional Realized Spread | `2·D·(ln P₊₅ − ln M)` |

### Low-Frequency Proxies (from daily OHLCV data)

| Measure | Full Name | Formula |
|---------|-----------|---------|
| CQS | Close Quoted Spread | `2·(Ask − Bid)/(Ask + Bid)` at close |
| HLR | High-Low Range | `2·(H − L)/(H + L)` |
| CSA | Corwin-Schultz Alpha | Corwin & Schultz (2012), overnight-adjusted |

## Dataset

- **Exchange**: Warsaw Stock Exchange (WSE/GPW)
- **Stocks**: 141 constituents
  - Small cap (< 50M EUR): 62 stocks (WSE001–WSE062)
  - Mid cap (50–250M EUR): 37 stocks (WSE063–WSE099)
  - Large cap (> 250M EUR): 42 stocks (WSE100–WSE141)
- **Period**: 2006-01-03 – 2016-12-30 (2,736 trading days)
- **Sub-periods**:
  - SP1: 2006-01-03 – 2009-08-21
  - SP2: 2009-08-24 – 2013-04-12
  - SP3: 2013-04-15 – 2016-12-30 (UTP system)
- **HF data**: 5-minute OHLCV bars with bid/ask quotes
- **LF data**: Daily OHLCV + end-of-day bid/ask

## Repository Structure

```
project/
├── data/
│   ├── generate_synthetic.py   # synthetic data generator (GBM simulation)
│   ├── daily_benchmarks.parquet
│   ├── daily_proxies.parquet
│   ├── monthly_benchmarks.parquet
│   ├── monthly_proxies.parquet
│   ├── size_classification.csv
│   └── trading_calendar.csv
├── src/
│   ├── trading_calendar.py     # WSE calendar, sub-period labelling
│   ├── hf_benchmarks.py        # PES, PPI, PQS, PRS computation
│   └── lf_proxies.py           # CQS, HLR, CSA computation
├── exp/                        # experiment scripts
├── tests/                      # unit tests
├── results/                    # output tables and figures
├── AGENTS.md
└── README.md
```

## Quick Start

```bash
# Generate synthetic data
python data/generate_synthetic.py

# Summary statistics are printed automatically
```

## Target Statistics (WSE-wide averages)

| Measure | Target Mean |
|---------|-------------|
| PES     | ≈ 1.47 %    |
| PPI     | ≈ 0.67 %    |
| PQS     | ≈ 1.54 %    |
| PRS     | ≈ 1.12 %    |
| CQS     | ≈ 1.58 %    |
| HLR     | ≈ 3.41 %    |
| CSA     | ≈ 0.91 %    |

## References

- Corwin, S. A., & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily
  high and low prices. *Journal of Finance*, 67(2), 719–760.
- Lee, C. M. C., & Ready, M. J. (1991). Inferring trade direction from intraday data.
  *Journal of Finance*, 46(2), 733–746.
- Goyenko, R. Y., Holden, C. W., & Trzcinka, C. A. (2009). Do liquidity measures measure
  liquidity? *Journal of Financial Economics*, 92(2), 153–181.
