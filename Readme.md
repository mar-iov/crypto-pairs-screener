# Statistical Arbitrage Pair Screener

Quantitative framework for identifying and ranking cointegrated asset pairs suitable for mean-reversion trading strategies.

## Features

- **Cointegration Testing**: Engle-Granger test for long-term equilibrium relationships
- **Mean Reversion Metrics**: Half-life estimation via OU process, Hurst exponent for regime detection
- **Dynamic Beta Estimation**: OLS, rolling window, and Kalman filter approaches
- **Composite Scoring**: Weighted ranking system combining correlation, cointegration strength, mean reversion speed, and liquidity

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Example

```python
from utils.data_loader import load_symbol_csv, combine_symbol_data
from utils.helpers import build_close_dict_from_combined
from screening.pair_evaluator import find_candidate_pairs
from config import DEFAULT_FILTERS

# load data
dfs = {
    'BTC': load_symbol_csv('data/binance_BTCUSDT_FULL_3m.csv'),
    'ETH': load_symbol_csv('data/binance_ETHUSDT_FULL_3m.csv'),
    # ... more symbols
}

# combine and screen
combined = combine_symbol_data(dfs, join='inner')
close_dict = build_close_dict_from_combined(combined)

results = find_candidate_pairs(
    close_dict,
    start_date='2025-03-01',
    end_date='2025-09-01',
    extra_filters=DEFAULT_FILTERS,
    beta_mode='kalman'
)

print(results.head(20))
```

## Configuration

Edit `config.py` to adjust:

- **Filter thresholds**: correlation, cointegration p-value, half-life bounds
- **Beta estimation mode**: 'ols', 'rolling', or 'kalman'
- **Scoring weights**: adjust importance of different metrics
- **Parallel processing**: enable/disable multiprocessing

## Key Metrics

- **Cointegration p-value**: Lower is better (< 0.05 recommended)
- **Half-life**: Time for spread to mean-revert (lower = faster)
- **Hurst exponent**: H < 0.5 indicates mean reversion
- **ADF p-value**: Tests spread stationarity (< 0.10 recommended)
- **Correlation**: Returns-based Pearson correlation
- **Beta variance**: Stability of hedge ratio over time

## Output

Results dataframe includes:
- Pair composition (`asset_a`, `asset_b`)
- Statistical tests (cointegration, ADF, correlation)
- Mean reversion characteristics (half-life, Hurst)
- Spread statistics (volatility, last value)
- Beta estimates and stability metrics
- Composite score for ranking
- Filter pass/fail status

## Notes

- Data should be timezone-aligned and duplicate-free
- Recommended minimum 1000+ observations per pair
- Half-life threshold should be calibrated to your timeframe
- Kalman filter requires `pykalman` package