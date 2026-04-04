"""
Iterative Approach for Asset Value and Volatility Estimation
Based on KMV Moody's method with Black-Scholes framework
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes_equity(v, L, r, T, sigma):
    """
    Black-Scholes formula for equity value (market capitalization) as a function of asset value and volatility.
    
    Parameters:
    -----------
    v : float
        Asset value
    L : float
        Debt (default point) 
    r : float
        Risk-free rate (annualized)
    T : float
        Time to maturity (in years, default 1 year)
    sigma : float
        Asset return volatility
        
    Returns:
    --------
    S : float
        Equity market capitalization
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(v / L) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    
    S = v * norm.cdf(d1) - L * np.exp(-r * T) * norm.cdf(d2)
    return S


def invert_black_scholes(S_obs, L, r, T, sigma):
    """
    Inverted Black-Scholes formula to find asset value v given observed equity value S and volatility sigma.
    
    Parameters:
    -----------
    S_obs : float
        Observed equity market capitalization
    L : float
        Debt (default point)
    r : float
        Risk-free rate (annualized)
    T : float
        Time to maturity (in years, default 1 year)
    sigma : float
        Asset return volatility
        
    Returns:
    --------
    v : float
        Asset value
    """
    # Define objective function: f(v) - S_obs = 0
    def objective(v):
        return black_scholes_equity(v, L, r, T, sigma) - S_obs
    
    # Set bounds for binary search
    v_min = L * 1e-6  # Very low but avoids log(0) issues
    v_max = (S_obs + L) * 1e6  # Extremely high, essentially "infinity" for practical purposes
    
    v = brentq(objective, v_min, v_max)
    return v


def iterative_asset_estimation(data_df, S_col='market_cap', L_col='L_t', r_col='THREEFY1',
                              T=1.0, 
                              sigma_0=None,
                              max_iterations=100,
                              tolerance=1e-6):
    """
    Iterative approach to estimate asset value and volatility.
    
    This method is popularized by KMV Moody's for credit risk modeling.
    
    Parameters:
    -----------
    data_df : pd.DataFrame
        DataFrame with columns for market cap, debt, and risk-free rate
    S_col : str, default 'market_cap'
        Column name for equity market capitalization
    L_col : str, default 'L_t'
        Column name for debt
    r_col : str, default 'THREEFY1'
        Column name for risk-free rate (assumed to be in %)
    T : float, default 1.0
        Time to maturity horizon in years (typically 1 year)
    sigma_0 : float, optional
        Initial asset volatility estimate. If None, computed from equity returns.
    max_iterations : int, default 100
        Maximum number of iterations for convergence
    tolerance : float, default 1e-6
        Convergence tolerance for volatility changes
        
    Returns:
    --------
    pd.DataFrame
        Original dataframe with added columns:
        - 'asset_value': estimated asset values
        - 'asset_volatility': estimated asset volatility (constant for all dates)
    """
    
    df = data_df.copy()
    
    # Extract Series from dataframe
    index = df.index
    S_daily = df[S_col].values
    L_daily = df[L_col].values
    r_daily = df[r_col].values / 100  # Convert from % to decimal
    
    
    n = len(S_daily)
    
    # Initialize asset volatility
    if sigma_0 is None:
        # Use equity volatility as initial guess
        equity_returns = np.diff(np.log(S_daily))
        sigma_0 = np.std(equity_returns)
    
    sigma_hat = sigma_0
    converged = False
    
    print(f"\nInitial asset volatility (sigma_0): {sigma_0:.6f}")
    
    # Iterative procedure
    for iteration in range(max_iterations):
        # Step 1: Invert Black-Scholes to get asset values
        v = np.zeros(n)
        for i in range(n):
            v[i] = invert_black_scholes(S_daily[i], L_daily[i], r_daily[i], T, sigma_hat)
        
        # Step 2: Compute asset returns and volatility
        asset_returns = np.diff(np.log(v))
        sigma_hat_new = np.std(asset_returns)
        
        # Check convergence
        sigma_diff = np.abs(sigma_hat_new - sigma_hat)
        
        if sigma_diff < tolerance:
            converged = True
            print(f"✓ Converged at iteration {iteration} (diff {sigma_diff:.2e} < tolerance {tolerance:.2e})")
            break
        
        sigma_hat = sigma_hat_new
    
    # Final inversion with converged volatility
    v_final = np.zeros(n)
    for i in range(n):
        v_final[i] = invert_black_scholes(S_daily[i], L_daily[i], r_daily[i], T, sigma_hat)
    
    # Add results to dataframe
    df['asset_value'] = v_final
    df['asset_volatility'] = sigma_hat
    
    print(f"\nIterative Approach Results:")
    print(f"  Converged: {converged}")
    print(f"  Iterations: {iteration + 1}")
    print(f"  Final Asset Volatility: {sigma_hat:.4f}")
    
    return df
