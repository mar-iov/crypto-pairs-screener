from typing import Dict
import pandas as pd

def build_close_dict_from_combined(combined: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Extract per-symbol close/volume dfs from wide combined dataframe."""
    symbols = sorted({col.split('_')[0] for col in combined.columns})
    close_dict = {}
    for sym in symbols:
        cols = []
        close_col = f"{sym}_close"
        vol_col = f"{sym}_volume"
        if close_col in combined.columns:
            cols.append(close_col)
        if vol_col in combined.columns:
            cols.append(vol_col)
        if not cols:
            continue
        df = combined[cols].copy()
        rename_map = {}
        if close_col in df.columns:
            rename_map[close_col] = 'close'
        if vol_col in df.columns:
            rename_map[vol_col] = 'volume'
        df = df.rename(columns=rename_map)
        close_dict[sym] = df
    return close_dict