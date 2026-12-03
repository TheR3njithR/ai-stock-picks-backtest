# AI stock picks vs buy-and-hold: backtest template

**Educational only. Not investment advice.** Uses historical prices more than a year old. Nothing here recommends any security or says what any security will do next. I am not a SEBI-registered investment adviser or research analyst. Past performance does not predict future results.

Channel: [TheDataScientist | Renjith R](https://www.youtube.com/channel/UCXxnCVcA0FUtqlohF2FGejQ)

Compares the 10 stocks an AI model picked as of a past date with SPY, QQQ and a **seeded random control** (one 10-stock portfolio with seed 42, plus 1,000 random draws from the S&P 500 as of the cutoff).

## Run it
```bash
pip install -r requirements.txt
jupyter notebook backtest.ipynb          # step-by-step, commented
# or the script:
python backtest.py --picks picks_EXAMPLE_PLACEHOLDER.csv --out out
```
`picks.csv` format: `model,ticker`. The included `picks_EXAMPLE_PLACEHOLDER.csv` is a made-up mega-cap list that only proves the pipeline works. It is not a result.

## Method
- Prices: Yahoo Finance via `yfinance` (adjusted closes). Entry = first close after the cutoff, exit = last close on or before the end date.
- Equal-weight, buy-and-hold, no costs or taxes.
- Metrics: total return, CAGR, max drawdown, annualised volatility, growth of $10,000, overlap with the SPY top-10.
- Random control: `numpy.random.default_rng(42)` over `sp500_universe_20240901.csv`.

## Data files
- `sp500_universe_20240901.csv`: S&P 500 components and weights on 30 Aug 2024 (Wayback snapshot of slickcharts.com/sp500 taken 1 Sep 2024, cross-checked against the Wikipedia "Historical components of the S&P 500" changes list).
- `spy_top10_at_cutoff.csv`: top 10 of the above, with the source in the header.

## Known limits
- **Look-ahead bias:** a model released after the cutoff may have seen what happened next.
- **Survivorship bias in the control:** tickers acquired, delisted or renamed since the cutoff often have no Yahoo price history and are dropped. The script lists them in the Excel "Notes" sheet.
- Ten stocks, one window. One stock can swing the result.
- Not investment advice.
