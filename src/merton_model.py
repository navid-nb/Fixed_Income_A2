"""
Merton Model for Credit Spread Computation (Question 5)
Using default frontier from Q4 and zero-coupon yields from Fed
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


def compute_merton_credit_spread(V, sigma_V, K_T, r_T, T):
    """
    Compute credit spread at a single maturity using Merton (1974) model.
    
    Parameters:
    -----------
    V : float
        Asset value (from Q3)
    sigma_V : float
        Asset volatility (from Q3)
    K_T : float
        Default point (frontier value at maturity T, from Q4)
    r_T : float
        Zero-coupon yield for maturity T (risk-free rate, from Fed)
    T : float
        Time to maturity (in years)
        
    Returns:
    --------
    cs_bps : float
        Credit spread in basis points
    y_T : float
        Yield on risky debt (continuously compounded)
    prob_def : float
        Risk-neutral probability of default
    """
    
    if sigma_V <= 0 or T <= 0:
        raise ValueError("Asset volatility must be positive and time to maturity must be greater than zero.")
    
    # Black-Scholes parameters
    sqrt_T = np.sqrt(T)
    d1 = (np.log(V / K_T) + (r_T + 0.5 * sigma_V**2) * T) / (sigma_V * sqrt_T)
    d2 = d1 - sigma_V * sqrt_T
    
    # Risky debt value: D(T) = K(T)*exp(-r*T)*N(d2) + V*N(-d1)
    D_T = K_T * np.exp(-r_T * T) * norm.cdf(d2) + V * norm.cdf(-d1)
    
    # Yield on risky debt: y(T) = -1/T * ln(D(T) / K(T))
    if D_T > 0:
        y_T = -np.log(D_T / K_T) / T
    else:
        raise ValueError("Invalid debt value. Please check the inputs.")
    
    # Credit spread: CS(T) = y(T) - r(T)
    cs = y_T - r_T
    cs_bps = cs * 10000  # Convert to basis points
    
    # Risk-neutral probability of default
    prob_def = norm.cdf(-d2)
    
    return cs_bps, y_T, prob_def


def compute_credit_spreads_term_structure(V, sigma_V, default_frontier_func, 
                                          risk_free_rates_dict, maturities=None):
    """
    Compute credit spread term structure across all maturities.
    
    Parameters:
    -----------
    V : float
        Asset value from end of 2025 (Q3)
    sigma_V : float
        Asset volatility from end of 2025 (Q3)
    default_frontier_func : callable
        Function that returns K(T) given maturity T (from Q4)
    risk_free_rates_dict : dict
        Dictionary {maturity: zero_coupon_yield} from Fed (Jan 2, 2026)
    maturities : array-like, optional
        Maturities (integers 1-30). If None, uses all available.
        
    Returns:
    --------
    df : pd.DataFrame
        Columns: ['maturity', 'default_point', 'risk_free_rate', 
                  'debt_yield', 'credit_spread_bps', 'prob_default']
    """
    
    if maturities is None:
        maturities = sorted(risk_free_rates_dict.keys())
    
    results = []
    
    for T in maturities:
        K_T = default_frontier_func(float(T))
        r_T = risk_free_rates_dict.get(T)
        
        if r_T is None:
            continue
        
        cs_bps, y_T, prob_def = compute_merton_credit_spread(V, sigma_V, K_T, r_T, T)
        
        results.append({
            'maturity': T,
            'default_point': K_T,
            'risk_free_rate': r_T,
            'debt_yield': y_T,
            'credit_spread_bps': cs_bps,
            'prob_default': prob_def
        })
    
    return pd.DataFrame(results)


def plot_credit_spread_term_structure(spreads_df, output_dir="output/", title_suffix=""):
    """
    Plot credit spreads and default probabilities.
    
    Parameters:
    -----------
    spreads_df : pd.DataFrame
        Output from compute_credit_spreads_term_structure()
    output_dir : str
        Directory to save the plot
    title_suffix : str
        Additional text for plot titles
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Credit spreads
    ax1.plot(spreads_df['maturity'], spreads_df['credit_spread_bps'], 
            'b-', linewidth=2.5, marker='o', markersize=4)
    ax1.fill_between(spreads_df['maturity'], spreads_df['credit_spread_bps'], alpha=0.2)
    ax1.set_xlabel('Time to Maturity (years)', fontsize=11)
    ax1.set_ylabel('Credit Spread (basis points)', fontsize=11)
    ax1.set_title(f'Term Structure of Credit Spreads {title_suffix}', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Default probabilities
    ax2.plot(spreads_df['maturity'], spreads_df['prob_default'] * 100, 
            'r-', linewidth=2.5, marker='o', markersize=4)
    ax2.fill_between(spreads_df['maturity'], spreads_df['prob_default'] * 100, alpha=0.2, color='red')
    ax2.set_xlabel('Time to Maturity (years)', fontsize=11)
    ax2.set_ylabel('Risk-Neutral Probability of Default (%)', fontsize=11)
    ax2.set_title(f'Term Structure of Default Probabilities {title_suffix}', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}credit_spread_term_structure{title_suffix.replace(" ", "_")}.png', dpi=300)
    plt.show()
