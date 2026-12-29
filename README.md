# Quant Risk Engine

[![CI](https://github.com/Priyansh956/Risk-engine-/actions/workflows/ci.yml/badge.svg)](https://github.com/Priyansh956/Risk-engine-/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A Python engine that measures how risky a stock portfolio is. Give it tickers and weights, and it returns volatility, Sharpe ratio, CAPM beta, Value at Risk (VaR), Conditional VaR and a correlated Monte Carlo forecast.

**[Open the live app](https://pkds-risk-engine.streamlit.app)** · [Read the case study](https://priyansh956.github.io/portfolio-website/projects/risk-engine/)

| Monte Carlo forecast | Efficient frontier |
|:---:|:---:|
| ![Monte Carlo fan chart](assets/monte_carlo_fan_chart.png) | ![Markowitz efficient frontier](assets/efficient_frontier.png) |

## What the backtest shows

VaR at 95% should be breached on about 5% of days. I tested a 60% AAPL, 40% MSFT portfolio over 753 trading days (2021 to 2023), re-estimating VaR each day from the previous 252 days.

| 95% VaR method | Breaches | Breach rate | Kupiec p-value |
|---|---:|---:|---:|
| Historical | 35 | 4.6% | 0.65 |
| Gaussian | 39 | 5.2% | 0.82 |
| Cornish-Fisher | 38 | 5.0% | 0.95 |

On average, all three look accurate, and the Kupiec test rejects none of them. Split by year, Gaussian VaR looks very different:

| Year | Breaches | Breach rate |
|---|---:|---:|
| 2021 | 3 | 1.2% |
| 2022 | 34 | 13.5% |
| 2023 | 2 | 0.8% |

A 252-day window reacts slowly, so VaR was too low when volatility jumped in 2022 and too high once it settled. The Kupiec test only counts breaches, so it misses this clustering.

## Features

- **Value at Risk:** historical, Gaussian and Cornish-Fisher VaR, Conditional VaR, and rolling backtests with the Kupiec test
- **Monte Carlo:** simulates assets together using a Cholesky factor of the covariance matrix ($\Sigma = LL^T$), then groups paths into bull (top 10%), base (middle 80%) and bear (bottom 10%) cases
- **CAPM:** beta, alpha, $R^2$ and residuals from an OLS regression
- **Markowitz:** simulated long-only portfolios with maximum Sharpe, minimum variance and an approximate efficient frontier
- **One entry point:** `analyze_portfolio()` validates the inputs, runs everything and returns a JSON-ready result

## Quickstart

```bash
git clone https://github.com/Priyansh956/Risk-engine-.git
cd Risk-engine-

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -e .
```

### Analyze a portfolio

```python
from risk_engine import analyze_portfolio

result = analyze_portfolio(
    tickers=["AAPL", "MSFT", "NVDA"],
    weights=[0.5, 0.3, 0.2],
    start_date="2021-01-01",
    mc_time_horizon=252,  # forecast one trading year
    mc_simulations=1000,
    random_state=42,
)

print(f"Annual return:     {result.portfolio_return:.2%}")
print(f"Annual volatility: {result.portfolio_volatility:.2%}")
print(f"Sharpe ratio:      {result.sharpe_ratio:.2f}")
print(f"Beta:              {result.portfolio_beta:.2f}")
print(f"95% daily VaR:     {result.var_metrics['historical_var_95']:.2%}")
print(f"Median outcome:    ${result.monte_carlo_summary['terminal_median']:.2f}")

data = result.to_dict(include_paths=False)  # JSON-ready
```

### Reproduce the backtest

```python
from risk_engine import backtest_var, calculate_log_returns, fetch_stock_data

prices = fetch_stock_data(["AAPL", "MSFT"], start="2020-01-01", end="2024-01-01")
returns = calculate_log_returns(prices).dropna()
portfolio = returns["AAPL"] * 0.6 + returns["MSFT"] * 0.4

result = backtest_var(portfolio, window=252, confidence=0.95, method="parametric")

print(f"{result['breaches']} breaches in {result['total_observations']} days")
print(f"Breach rate: {result['breach_rate']:.1%}, Kupiec p-value: {result['kupiec_p_value']:.2f}")

by_year = result["breach_series"].groupby(result["breach_series"].index.year)
print(by_year.agg(["sum", "mean"]))
```

`method` can be `"historical"`, `"parametric"` (Gaussian) or `"modified"` (Cornish-Fisher). Yahoo Finance sometimes revises its price history, so your numbers may differ slightly.

### Run the app locally

```bash
streamlit run app.py
```

## Return conventions

All annual returns are compounded from daily log returns, assuming 252 trading days a year:

$$R_{\text{annual}} = \exp(\bar{r}_{\text{daily, log}} \times 252) - 1$$

- **Risk-free rate:** effective annual yield, for example 0.04 for 4%. The daily rate is $(1 + R_f)^{1/252} - 1$.
- **CAPM expected return:** $R_f + \beta (R_m - R_f)$

## Project structure

```text
app.py                 Streamlit app
src/risk_engine/
  portfolio.py         analyze_portfolio() and its result object
  var.py               VaR, Conditional VaR and backtesting
  monte_carlo.py       Correlated simulation and scenarios
  markowitz.py         Portfolio simulation and efficient frontier
  capm.py              Beta and CAPM regression
  returns.py, risk.py  Returns, volatility, covariance, correlation
  data_loader.py       Prices, benchmark and risk-free rate (Yahoo Finance)
tests/                 54 tests
notebooks/main.ipynb   Original research walkthrough
```

## Development

```bash
pip install -r requirements-dev.txt

pytest
ruff check .
ruff format --check .
```

CI runs all three on every push and pull request.

## Limitations

- **VaR reacts slowly:** every day in the window counts equally, so sudden changes in volatility are picked up late.
- **Simulated returns have thin tails:** Monte Carlo uses geometric Brownian motion with constant volatility, so it understates extreme moves.
- **The efficient frontier is approximate:** it comes from random portfolios, not an exact optimizer.
- **Data quality depends on Yahoo Finance:** each analysis needs at least 252 trading days of history.

## Roadmap

- [ ] Volatility-weighted VaR (EWMA or GARCH) and a test for breach clustering
- [ ] Exact minimum-variance and maximum-Sharpe portfolios with `scipy.optimize`
- [ ] Indian market support: NSE tickers, NIFTY 50 benchmark and an Indian risk-free rate

## Disclaimer

This project is for learning and is not financial advice. Past results don't predict future performance.

## License

[MIT](LICENSE)
