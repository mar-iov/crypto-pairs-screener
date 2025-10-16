# main.py
"""Main entry point for stat arb pair screening."""

import os
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

from utils.data_loader import load_symbol_csv, combine_symbol_data
from utils.helpers import build_close_dict_from_combined
from screening.pair_evaluator import find_candidate_pairs
from config import (
    DEFAULT_RESAMPLE_INTERVAL, DEFAULT_MIN_OBS, DEFAULT_CORR_WINDOW,
    DEFAULT_FILTERS, BETA_MODE, ROLLING_WINDOW, KALMAN_DELTA, USE_PARALLEL,
    MAX_WORKERS
)


def main():
    """Run pair screening on crypto data."""

    # Update this path to your actual data folder
    base = r'C:\Users\Utente\PycharmProjects\StatarbMarketScreener\data'

    files = {
        'ARB': os.path.join(base, 'binance_ARBUSDT_FULL_3m.csv'),
        'BNB': os.path.join(base, 'binance_BNBUSDT_FULL_3m.csv'),
        'BTC': os.path.join(base, 'binance_BTCUSDT_FULL_3m.csv'),
        'DOGE': os.path.join(base, 'binance_DOGEUSDT_FULL_3m.csv'),
        'ETH': os.path.join(base, 'binance_ETHUSDT_FULL_3m.csv'),
        'PYTH': os.path.join(base, 'binance_PYTHUSDT_FULL_3m.csv'),
        'SOL': os.path.join(base, 'binance_SOLUSDT_FULL_3m.csv'),
    }

    print("Loading data...")
    dfs = {}
    for sym, path in files.items():
        if os.path.exists(path):
            dfs[sym] = load_symbol_csv(path, datetime_col='datetime_ny')
        else:
            print(f"Warning: missing {sym}")

    print("Combining symbols...")
    combined = combine_symbol_data(dfs, join='inner')
    close_dict = build_close_dict_from_combined(combined)

    # date range for screening
    start_date = '2025-03-01'
    end_date = '2025-09-01'

    print(f"Screening pairs: {start_date} to {end_date}")
    print(f"Beta mode: {BETA_MODE}, filters: {DEFAULT_FILTERS}\n")

    df_pairs = find_candidate_pairs(
        close_dict,
        resample_interval=DEFAULT_RESAMPLE_INTERVAL,
        min_obs=DEFAULT_MIN_OBS,
        corr_window=DEFAULT_CORR_WINDOW,
        extra_filters=DEFAULT_FILTERS,
        start_date=start_date,
        end_date=end_date,
        beta_mode=BETA_MODE,
        rolling_window=ROLLING_WINDOW,
        kalman_delta=KALMAN_DELTA,
        parallel=USE_PARALLEL,
        max_workers=MAX_WORKERS
    )

    print(f"Total pairs evaluated: {len(df_pairs)}")
    print(f"Passed all filters: {df_pairs['passed_filters'].sum()}\n")

    print("Top pairs by composite score:")
    pd.set_option('display.max_rows', 200)
    pd.set_option('display.max_columns', 200)
    print(df_pairs.head(50))

    # save
    output = 'pair_screening_results.csv'
    df_pairs.to_csv(output, index=False)
    print(f"\nResults saved to {output}")


if __name__ == '__main__':
    main()