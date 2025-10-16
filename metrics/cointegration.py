from typing import Optional, Tuple
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller

def pair_cointegration_pvalue(S1: pd.Series, S2: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    """Engle-Granger test; returns (pvalue, test_stat)."""
    try:
        score, pvalue, _ = coint(S1, S2)
        return float(pvalue), float(score)
    except Exception:
        return None, None

def pair_adf_pvalue(series: pd.Series) -> Optional[float]:
    """ADF stationarity test p-value."""
    try:
        res = adfuller(series.dropna(), autolag='AIC', maxlag=10)
        return float(res[1])
    except Exception:
        return None