from typing import Optional, Tuple
import pandas as pd
import numpy as np
import statsmodels.api as sm

try:
    from pykalman import KalmanFilter
    _HAVE_PYKALMAN = True
except Exception:
    KalmanFilter = None
    _HAVE_PYKALMAN = False

def pair_correlation(S1: pd.Series, S2: pd.Series, window: Optional[int] = None) -> Optional[float]:
    """Pearson corr on returns; optionally rolling window."""
    try:
        r1 = S1.pct_change().dropna()
        r2 = S2.pct_change().dropna()
        common_idx = r1.index.intersection(r2.index)
        if window is None:
            return float(r1.loc[common_idx].corr(r2.loc[common_idx]))
        else:
            return float(r1.loc[common_idx].tail(window).corr(r2.loc[common_idx].tail(window)))
    except Exception:
        return None


def pair_spread_series(S1: pd.Series, S2: pd.Series,
                       beta_mode: str = "ols",
                       rolling_window: int = 500,
                       kalman_delta: float = 1e-5) -> Tuple[pd.Series, float, dict]:
    """
    Construct spread = S1 - beta*S2 with dynamic or static beta.
    beta_mode: 'ols' (static), 'rolling', or 'kalman'
    Returns: (spread_series, last_beta, diagnostics_dict)
    """
    diagnostics = {}
    common_idx = S1.index.intersection(S2.index)
    S1 = S1.reindex(common_idx).astype(float)
    S2 = S2.reindex(common_idx).astype(float)

    if beta_mode == "ols":
        try:
            X = sm.add_constant(S2)
            model = sm.OLS(S1, X).fit()
            beta = float(model.params[1])
            spread = S1 - beta * S2
            diagnostics['beta_series'] = pd.Series(beta, index=common_idx)
            return spread, beta, diagnostics
        except Exception:
            spread = S1 - S2
            return spread, 1.0, diagnostics

    if beta_mode == "rolling":
        # rolling cov/var
        cov = S1.rolling(rolling_window).cov(S2)
        var2 = S2.rolling(rolling_window).var()
        beta_series = (cov / var2).replace([np.inf, -np.inf], np.nan).ffill()
        if beta_series.dropna().empty:
            return pair_spread_series(S1, S2, beta_mode="ols")
        beta_series = beta_series.reindex(common_idx).ffill().bfill()
        spread = S1 - beta_series * S2
        diagnostics['beta_series'] = beta_series
        last_beta = float(beta_series.iloc[-1])
        return spread, last_beta, diagnostics

    if beta_mode == "kalman":
        if not _HAVE_PYKALMAN:
            raise RuntimeError("pykalman required for kalman beta (pip install pykalman)")
        n = len(S2)
        obs = np.vstack([S2.values, np.ones(n)]).T.reshape((n, 1, 2))
        trans_cov = kalman_delta / (1.0 - kalman_delta) * np.eye(2)
        kf = KalmanFilter(
            transition_matrices=np.eye(2),
            observation_matrices=obs,
            initial_state_mean=np.zeros(2),
            initial_state_covariance=np.eye(2),
            transition_covariance=trans_cov,
            observation_covariance=1.0
        )
        try:
            state_means, state_covs = kf.filter(S1.values)
            betas = pd.Series(state_means[:, 0], index=common_idx)
            intercepts = pd.Series(state_means[:, 1], index=common_idx)
            spread = S1 - betas * S2
            diagnostics['beta_series'] = betas
            diagnostics['intercept_series'] = intercepts
            return spread, float(betas.iloc[-1]), diagnostics
        except Exception:
            return pair_spread_series(S1, S2, beta_mode="ols")

    # fallback
    spread = S1 - S2
    return spread, 1.0, diagnostics