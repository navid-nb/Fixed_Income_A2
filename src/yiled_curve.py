import pandas as pd
import numpy as np


def load_zero_coupon_yields(csv_path):
    """Load Fed zero-coupon yield data. Returns DataFrame indexed by Date."""
    df = pd.read_csv(csv_path, skiprows=9, index_col=0, parse_dates=True)
    return df


def get_rates_dict(date_str, yields_df):
    """
    Get zero-coupon yields as a dict {maturity: rate} for a given date.
    
    Parameters:
    -----------
    date_str : str
        Date string (e.g., "2026-01-02")
    yields_df : pd.DataFrame
        Output from load_zero_coupon_yields()
        
    Returns:
    --------
    dict : {maturity (int): rate (float in decimals)}
    """
    row = yields_df.loc[date_str]
    rates = {}
    for T in range(1, 31):
        col = f"SVENY{T:02d}"
        if col in yields_df.columns:
            rates[T] = row[col] / 100.0  # Convert % to decimal
    return rates