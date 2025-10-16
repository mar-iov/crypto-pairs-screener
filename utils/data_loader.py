from typing import Optional, List, Dict
import pandas as pd

def load_symbol_csv(path: str, datetime_col: str = 'datetime_ny',
                    rename_prefix: Optional[str] = None,
                    parse_dates: bool = True) -> pd.DataFrame:
    """Load CSV, set datetime index, optionally prefix columns."""
    df = pd.read_csv(path, parse_dates=[datetime_col] if parse_dates else None)
    df = df.set_index(datetime_col).sort_index()
    if rename_prefix:
        df = df.add_prefix(f"{rename_prefix}_")
    return df

def combine_symbol_data(dfs, join='inner'):
    """Align multiple symbol dataframes on datetime index."""
    frames = []
    for sym, df in dfs.items():
        df = df.copy()
        # force UTC-naive for compatibility
        df.index = pd.to_datetime(df.index, utc=True)
        df.index = df.index.tz_convert(None)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep='first')]
        df = df.rename(columns=lambda x: f"{sym}_{x}")
        frames.append(df)

    combined = pd.concat(frames, axis=1, join=join)
    return combined

def resample_ohlcv(df: pd.DataFrame, interval: str = '3T', symbol_list: Optional[List[str]] = None):
    """Resample combined df with per-symbol OHLCV columns to specified interval."""
    if symbol_list is None:
        symbols = sorted({col.split('_')[0] for col in df.columns})
    else:
        symbols = symbol_list

    out = {}
    for sym in symbols:
        cols = [f"{sym}_open", f"{sym}_high", f"{sym}_low", f"{sym}_close", f"{sym}_volume"]
        present = [c for c in cols if c in df.columns]
        if not present:
            if f"{sym}_close" in df.columns:
                tmp = df[[f"{sym}_close"]].resample(interval).last().ffill()
                out[sym] = tmp.rename(columns={f"{sym}_close": "close"})
            else:
                continue
        else:
            agg = {}
            if f"{sym}_open" in present:
                agg[f"{sym}_open"] = 'first'
            if f"{sym}_high" in present:
                agg[f"{sym}_high"] = 'max'
            if f"{sym}_low" in present:
                agg[f"{sym}_low"] = 'min'
            if f"{sym}_close" in present:
                agg[f"{sym}_close"] = 'last'
            if f"{sym}_volume" in present:
                agg[f"{sym}_volume"] = 'sum'
            res = df[present].resample(interval).agg(agg)
            col_map = {}
            for c in res.columns:
                if c.endswith('_open'):
                    col_map[c] = 'open'
                elif c.endswith('_high'):
                    col_map[c] = 'high'
                elif c.endswith('_low'):
                    col_map[c] = 'low'
                elif c.endswith('_close'):
                    col_map[c] = 'close'
                elif c.endswith('_volume'):
                    col_map[c] = 'volume'
            res = res.rename(columns=col_map)
            if 'close' in res.columns:
                res['close'].ffill(inplace=True)
            if 'open' in res.columns:
                res['open'].ffill(inplace=True)
            if 'high' in res.columns:
                res['high'].ffill(inplace=True)
            if 'low' in res.columns:
                res['low'].ffill(inplace=True)
            if 'volume' in res.columns:
                res['volume'].fillna(0, inplace=True)
            out[sym] = res
    return out