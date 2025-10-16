import pandas as pd
import numpy as np
import statsmodels.api as sm
from typing import Optional

def hurst_exponent(series: pd.Series,
                   min_lag: int = 2,
                   max_lag: int = 64,
                   num_lags: int = 6) -> float:
    """
    Hurst exponent via log-log variance regression.
    H < 0.5: mean-reverting, H = 0.5: random walk, H > 0.5: trending
    """
    if series is None or len(series) < (max_lag * 2):
        return np.nan

    ts = pd.Series(series).dropna().astype(float)
    if ts.std() == 0 or len(ts) < 20:
        return np.nan

    ts = (ts - ts.mean()) / ts.std(ddof=0)

    # log-spaced lags
    lags = np.unique(np.logspace(np.log10(min_lag),
                                 np.log10(max_lag),
                                 num=num_lags, dtype=int))
    valid_lags, log_lags, log_vars = [], [], []

    for lag in lags:
        diff = ts.diff(lag).dropna()
        var = np.var(diff)
        if np.isfinite(var) and var > 0:
            valid_lags.append(lag)
            log_lags.append(np.log(lag))
            log_vars.append(np.log(var))

    if len(valid_lags) < 2:
        return np.nan

    slope, intercept = np.polyfit(log_lags, log_vars, 1)
    H = slope / 2.0

    if not np.isfinite(H) or H < -0.5 or H > 2:
        return np.nan

    return float(H)


def calculate_half_life(spread: pd.Series, resample_interval: str = None, method: str = "ecm") -> dict:
    """OU half-life via AR(1) regression on spread."""
    spread = spread.dropna()
    if len(spread) < 3:
        return {"half_life_bars": np.inf, "half_life_time": np.inf, "hurst": np.nan}

    spread_lag = spread.shift(1)
    delta_spread = spread - spread_lag
    spread_lag = spread_lag.loc[delta_spread.index].dropna()
    delta_spread = delta_spread.loc[spread_lag.index]

    if len(delta_spread) < 3:
        return {"half_life_bars": np.inf, "half_life_time": np.inf, "hurst": np.nan}

    X = sm.add_constant(spread_lag)
    try:
        res = sm.OLS(delta_spread, X).fit()
        beta = res.params.iloc[-1]
    except Exception:
        return {"half_life_bars": np.inf, "half_life_time": np.inf, "hurst": np.nan}

    if beta >= 0 or np.isnan(beta):
        half_life_bars = np.inf
    else:
        half_life_bars = -np.log(2) / beta

    half_life_time = half_life_bars
    if resample_interval is not None and np.isfinite(half_life_bars):
        bar_minutes = pd.to_timedelta(resample_interval).total_seconds() / 60.0
        half_life_time = half_life_bars * bar_minutes

    hurst_val = hurst_exponent(spread)

    return {
        "half_life_bars": float(half_life_bars),
        "half_life_time": float(half_life_time),
        "hurst": hurst_val
    }