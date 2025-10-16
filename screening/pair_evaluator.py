from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
import statsmodels.api as sm
import concurrent.futures
import math

from metrics.cointegration import pair_cointegration_pvalue, pair_adf_pvalue
from metrics.mean_reversion import calculate_half_life
from metrics.spread import pair_correlation, pair_spread_series

def evaluate_pair(pair: Tuple[str, str],
                  close_dict: Dict[str, pd.DataFrame],
                  min_obs: int,
                  resample_interval: Optional[str],
                  corr_window: Optional[int],
                  extra_filters: dict,
                  start_date: Optional[pd.Timestamp] = None,
                  end_date: Optional[pd.Timestamp] = None,
                  beta_mode: str = "ols",
                  rolling_window: int = 500,
                  kalman_delta: float = 1e-5) -> Optional[dict]:
    """
    Compute pair statistics and apply filters.
    extra_filters: thresholds dict (min_corr, max_cointegr_p, max_adf_p, max_half_life, etc.)
    Returns dict of metrics or None if insufficient data.
    """
    a, b = pair
    df_a = close_dict.get(a)
    df_b = close_dict.get(b)
    if df_a is None or df_b is None:
        return None

    # date window
    if start_date is not None:
        sdt = pd.to_datetime(start_date)
        df_a = df_a[df_a.index >= sdt]
        df_b = df_b[df_b.index >= sdt]
    if end_date is not None:
        edt = pd.to_datetime(end_date)
        df_a = df_a[df_a.index <= edt]
        df_b = df_b[df_b.index <= edt]

    if 'close' not in df_a.columns or 'close' not in df_b.columns:
        return None

    # align
    series_a = df_a['close'].dropna()
    series_b = df_b['close'].dropna()
    common_index = series_a.index.intersection(series_b.index)
    series_a = series_a.reindex(common_index).dropna()
    series_b = series_b.reindex(common_index).dropna()

    if len(series_a) < min_obs or len(series_b) < min_obs:
        return None

    # correlation
    corr = pair_correlation(series_a, series_b, window=corr_window)

    # cointegration
    pval, test_stat = pair_cointegration_pvalue(series_a, series_b)

    # spread construction
    spread, used_beta, diag = pair_spread_series(series_a, series_b,
                                                 beta_mode=beta_mode,
                                                 rolling_window=rolling_window,
                                                 kalman_delta=kalman_delta)

    spread_z = (spread - spread.mean()) / (spread.std() if spread.std() != 0 else 1.0)

    # half-life & hurst
    hl_result = calculate_half_life(spread, resample_interval)
    half_life_bars = hl_result.get("half_life_bars", np.nan)
    half_life_time = hl_result.get("half_life_time", None)
    hurst_val = hl_result["hurst"]

    # spread stationarity
    adf_p = pair_adf_pvalue(spread)

    # liquidity
    vol_a = df_a['volume'].reindex(common_index).fillna(0) if 'volume' in df_a.columns else pd.Series(0, index=common_index)
    vol_b = df_b['volume'].reindex(common_index).fillna(0) if 'volume' in df_b.columns else pd.Series(0, index=common_index)
    avg_vol_a = float(vol_a.mean()) if len(vol_a) > 0 else 0.0
    avg_vol_b = float(vol_b.mean()) if len(vol_b) > 0 else 0.0
    median_vol_a = float(vol_a.median()) if len(vol_a) > 0 else 0.0
    median_vol_b = float(vol_b.median()) if len(vol_b) > 0 else 0.0
    avg_volume = float((avg_vol_a + avg_vol_b) / 2.0)

    # spread stats
    spread_vol = float(spread.std())
    spread_mean = float(spread.mean())
    last_spread = float(spread.iloc[-1])

    # beta stability
    beta_series = diag.get('beta_series', None)
    roll_beta_var = float(beta_series.dropna().var()) if beta_series is not None and not beta_series.dropna().empty else np.nan
    kalman_beta_var = roll_beta_var if beta_mode == "rolling" else (float(beta_series.dropna().var()) if beta_series is not None and not beta_series.dropna().empty else np.nan)

    # apply filters
    min_corr = extra_filters.get('min_corr', 0.6)
    max_cointegr_p = extra_filters.get('max_cointegr_p', 0.05)
    max_adf_p = extra_filters.get('max_adf_p', 0.10)
    max_half_life = extra_filters.get('max_half_life', 300)
    min_avg_volume = extra_filters.get('min_avg_volume', 0.0)
    min_spread_vol = extra_filters.get('min_spread_vol', 0.0)
    max_beta_var = extra_filters.get('max_beta_var', np.inf)
    max_hurst = extra_filters.get('max_hurst', 0.4)

    passed_filters = True
    reasons = []

    if corr is None or (min_corr is not None and corr < min_corr):
        passed_filters = False
        reasons.append('low_corr')
    if pval is None or (max_cointegr_p is not None and pval > max_cointegr_p):
        passed_filters = False
        reasons.append('no_cointegr')
    if adf_p is None or (max_adf_p is not None and adf_p > max_adf_p):
        passed_filters = False
        reasons.append('spread_not_stationary')
    if np.isnan(half_life_bars) or (max_half_life is not None and half_life_bars > max_half_life):
        passed_filters = False
        reasons.append('halflife_too_long')
    if avg_volume < min_avg_volume:
        passed_filters = False
        reasons.append('low_liquidity')
    if spread_vol < min_spread_vol:
        passed_filters = False
        reasons.append('low_spread_vol')
    if not np.isnan(roll_beta_var) and roll_beta_var > max_beta_var:
        passed_filters = False
        reasons.append('rolling_beta_too_variable')
    if not np.isnan(kalman_beta_var) and kalman_beta_var > max_beta_var:
        reasons.append('kalman_beta_too_variable')
    if hurst_val is None or np.isnan(hurst_val) or hurst_val > max_hurst:
        passed_filters = False
        reasons.append('hurst_not_mean_reverting')

    # composite score: weighted combo of key metrics
    # weights: correlation(10%), cointegration strength(30%), mean reversion speed(20%), hurst(30%), liquidity(10%)
    corr_score = corr if corr is not None else 0.0
    coint_score = -math.log(pval) if (pval is not None and pval > 0) else 0.0
    inv_halflife = (1.0 / (1.0 + half_life_bars)) if (half_life_bars is not None and half_life_bars > 0) else 0.0
    hurst_score = max(0.0, 0.5 - hurst_val) if hurst_val is not None else 0.0
    liq_score = math.log1p(avg_volume)

    score = (
            0.10 * corr_score
            + 0.30 * coint_score
            + 0.20 * inv_halflife
            + 0.30 * hurst_score
            + 0.10 * (liq_score / (1 + liq_score))
    )

    result = {
        'asset_a': a,
        'asset_b': b,
        'n_obs': len(common_index),
        'corr': corr,
        'coint_pvalue': pval,
        'coint_stat': test_stat,
        'adf_pvalue': adf_p,
        'half_life_bars': half_life_bars,
        'half_life_time': half_life_time,
        'hurst': hurst_val,
        'hurst_score': hurst_score,
        'spread_mean': spread_mean,
        'spread_vol': spread_vol,
        'last_spread': last_spread,
        'beta_ols': None,
        'rolling_beta_var': roll_beta_var,
        'kalman_beta_var': kalman_beta_var,
        'beta_used': used_beta,
        'avg_volume': avg_volume,
        'median_vol_a': median_vol_a,
        'median_vol_b': median_vol_b,
        'passed_filters': passed_filters,
        'fail_reasons': reasons,
        'score': score
    }

    # compute OLS beta for reference
    try:
        X = sm.add_constant(series_b)
        mod = sm.OLS(series_a, X).fit()
        result['beta_ols'] = float(mod.params[1])
    except Exception:
        result['beta_ols'] = None

    return result


# ---------------------------
# Main screening API
# ---------------------------

def find_candidate_pairs(close_dict: Dict[str, pd.DataFrame],
                         symbols: Optional[List[str]] = None,
                         resample_interval: Optional[str] = None,
                         join: str = 'inner',
                         min_obs: int = 1000,
                         corr_window: Optional[int] = None,
                         extra_filters: Optional[dict] = None,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         beta_mode: str = 'kalman',
                         rolling_window: int = 500,
                         kalman_delta: float = 1e-5,
                         parallel: bool = False,
                         max_workers: int = 6) -> pd.DataFrame:
    """
    Screen all pairs for stat arb opportunities.
    close_dict: {symbol: df with 'close' and optionally 'volume'}
    Returns sorted dataframe of pair metrics.
    """
    if extra_filters is None:
        extra_filters = {}

    if symbols is None:
        symbols = sorted(list(close_dict.keys()))
    else:
        symbols = [s for s in symbols if s in close_dict]

    # resample if needed
    proc_dict = {}
    for sym in symbols:
        df = close_dict[sym].copy()
        if resample_interval is not None:
            to_resample = {}
            if 'close' in df.columns:
                to_resample['close'] = 'last'
            if 'volume' in df.columns:
                to_resample['volume'] = 'sum'
            if to_resample:
                df = df.resample(resample_interval).agg(to_resample)
                if 'close' in df.columns:
                    df['close'] = df['close'].ffill()
                if 'volume' in df.columns:
                    df['volume'] = df['volume'].fillna(0)
        proc_dict[sym] = df

    # build pair list
    n = len(symbols)
    pairs_to_test = [(symbols[i], symbols[j]) for i in range(n) for j in range(i+1, n)]

    results = []

    if parallel:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as exe:
            futures = {
                exe.submit(evaluate_pair, pair, proc_dict, min_obs, resample_interval, corr_window,
                           extra_filters, start_date, end_date, beta_mode, rolling_window, kalman_delta): pair
                for pair in pairs_to_test
            }
            for fut in concurrent.futures.as_completed(futures):
                try:
                    r = fut.result()
                    if r is not None:
                        results.append(r)
                except Exception:
                    continue
    else:
        for pair in pairs_to_test:
            r = evaluate_pair(pair, proc_dict, min_obs, resample_interval, corr_window,
                              extra_filters, start_date, end_date, beta_mode, rolling_window, kalman_delta)
            if r is not None:
                results.append(r)

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values(['score', 'coint_pvalue'], ascending=[False, True]).reset_index(drop=True)
    return df
