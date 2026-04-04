"""WRDS Data Retrieval Functions"""

import pandas as pd
import wrds
from scipy.interpolate import interp1d

GVKEY = '006266'
PERMNO = 22111

def get_wrds_connection():
    """Connect to WRDS database."""
    return wrds.Connection(wrds_username='navid_namazi')

def get_debt_data(start_date='2024-10-01', end_date='2025-12-31'):
    """Download debt data from Compustat Fundamentals Quarterly in dollars."""
    db = get_wrds_connection()
    
    sql = f"""
    SELECT gvkey, datadate, dlttq, dlcq
    FROM comp.fundq
    WHERE gvkey = '{GVKEY}'
    AND datadate >= '{start_date}'
    AND datadate <= '{end_date}'
    ORDER BY datadate
    """
    
    df = db.raw_sql(sql)
    df['dlttq'] = pd.to_numeric(df['dlttq'], errors='coerce') * 1_000_000  # Convert from millions to dollars
    df['dlcq'] = pd.to_numeric(df['dlcq'], errors='coerce') * 1_000_000    # Convert from millions to dollars
    df = df.rename(columns={'datadate': 'date'})
    df['date'] = pd.to_datetime(df['date'])
    
    return df[['date', 'dlttq', 'dlcq']].sort_values('date').reset_index(drop=True)

def get_market_cap_data(start_date='2024-10-01', end_date='2025-12-31'):
    """Download market cap data in dollars (price × shares outstanding in thousands × 1000)."""
    db = wrds.Connection(wrds_username='navid_namazi')
    
    query = f"""
        SELECT dlycaldt as date, dlyprc as close_price, shrout, 
               abs(dlyprc) * shrout * 1000 as market_cap
        FROM crsp.dsf_v2
        WHERE permno = 22111
        AND dlycaldt >= '{start_date}'
        AND dlycaldt <= '{end_date}'
        ORDER BY date
    """
    
    # Execute query
    data = db.raw_sql(query)
    
    # Close connection
    db.close()
    
    return data

def interpolate_debt_series(debt_quarterly):
    """Interpolate quarterly debt to daily frequency."""
    debt_quarterly['date'] = pd.to_datetime(debt_quarterly['date'])
    debt_quarterly = debt_quarterly.sort_values('date').reset_index(drop=True)
    
    start_date = debt_quarterly['date'].min()
    end_date = debt_quarterly['date'].max()
    daily_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    quarterly_days = (debt_quarterly['date'] - start_date).dt.days.values
    daily_days = (daily_dates - start_date).days.values
    
    result = pd.DataFrame({'date': daily_dates})
    
    for col in ['dlttq', 'dlcq']:
        f = interp1d(quarterly_days, debt_quarterly[col].values, kind='linear', fill_value='extrapolate')
        result[col] = f(daily_days)
    
    result["L_t"]= result["dlcq"] + 0.5*result["dlttq"]
    return result

