# Screening parameters
DEFAULT_RESAMPLE_INTERVAL = '3T'
DEFAULT_MIN_OBS = 1000
DEFAULT_CORR_WINDOW = 43200

# Processor settings
USE_PARALLEL = True
MAX_WORKERS = 3

# Filter thresholds
DEFAULT_FILTERS = {
    'min_corr': 0.5,
    'max_cointegr_p': 0.04,
    'max_adf_p': 0.10,
    'max_half_life': 3360,
    'min_avg_volume': 0.0,
    'min_spread_vol': 0.0,
    'max_beta_var': 1.0,
    'max_hurst': 0.4
}

# Beta estimation
BETA_MODE = 'kalman'  # 'ols', 'rolling', 'kalman'
ROLLING_WINDOW = 1440
KALMAN_DELTA = 1e-5

# Scoring weights
SCORE_WEIGHTS = {
    'correlation': 0.10,
    'cointegration': 0.30,
    'mean_reversion': 0.20,
    'hurst': 0.30,
    'liquidity': 0.10
}