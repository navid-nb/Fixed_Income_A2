"""
Default Frontier Construction
Linear interpolation/extrapolation of default points across maturities
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def construct_default_frontier(L_t, dlttq):
    """
    Construct default frontier using linear interpolation/extrapolation.
    
    Parameters:
    -----------
    L_t : float
        1-year default point
    dlttq : float
        20-year default point

    Returns:
    --------
    default_frontier_df : pd.DataFrame
        DataFrame with 'maturity' and 'default_point' columns
    info_dict : dict
        Dictionary with frontier parameters (L_t, dlttq, slope, etc.)
    """
    
    # Calculate slope
    slope = (dlttq - L_t) / (20 - 1)
    
    # Calculate slope
    slope = (dlttq - L_t) / (20 - 1)
    
    # Create maturities
    maturities = np.linspace(0, 30, 100)
    
    # Default frontier function
    def default_point(T):
        """D(T) = L_t + slope * (T - 1)"""
        return L_t + slope * (T - 1)
    
    # Compute default points
    default_points = default_point(maturities)
    
    # Create results dataframe
    default_frontier_df = pd.DataFrame({
        'maturity': maturities,
        'default_point': default_points
    })
    
    # Store info
    info_dict = {
        'L_t': L_t,
        'dlttq': dlttq,
        'slope': slope,
        'default_point_func': default_point
    }
    
    return default_frontier_df, info_dict


def plot_default_frontier(default_frontier_df, info_dict, output_folder = 'output'):
    """
    Plot the default frontier.
    
    Parameters:
    -----------
    default_frontier_df : pd.DataFrame
        Output from construct_default_frontier()
    info_dict : dict
        Info dictionary from construct_default_frontier()
    """
    
    maturities = default_frontier_df['maturity'].values
    default_points = default_frontier_df['default_point'].values
    
    L_t = info_dict['L_t']
    dlttq = info_dict['dlttq']
    slope = info_dict['slope']
    
    plt.figure(figsize=(12, 6))
    plt.plot(maturities, default_points / 1e9, 'b-', linewidth=2.5, label='Default Frontier: D(T)')
    plt.axvline(x=1, color='green', linestyle='--', alpha=0.6, label=f'T=1: L_t = ${L_t/1e9:.1f}B')
    plt.axvline(x=20, color='red', linestyle='--', alpha=0.6, label=f'T=20: DLTTQ = ${dlttq/1e9:.1f}B')
    plt.axhline(y=L_t/1e9, color='green', linestyle=':', alpha=0.4)
    plt.axhline(y=dlttq/1e9, color='red', linestyle=':', alpha=0.4)
    
    plt.scatter([1, 20], [L_t/1e9, dlttq/1e9], color='red', s=100, zorder=5)
    
    plt.xlabel('Time to Maturity (years)', fontsize=12)
    plt.ylabel('Default Point (Billions of Dollars)', fontsize=12)
    plt.title('Johnson & Johnson - Default Frontier (0-30 years)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.xlim(0, 30)
    plt.tight_layout()
    
    # Save plot before showing
    os.makedirs(output_folder, exist_ok=True)
    plt.savefig(os.path.join(output_folder, 'part1-q4_default_frontier.png'), dpi=300)
    
    plt.show()


def print_default_frontier_summary(default_frontier_df, info_dict):
    """Print summary statistics for default frontier."""
    
    print("="*80)
    print("DEFAULT FRONTIER CONSTRUCTION")
    print("="*80)
    print(f"\nReference Points (as of 2025-12-31):")
    print(f"  L_t (1-year default point):   ${info_dict['L_t']:,.0f}")
    print(f"  DLTTQ (20-year default point): ${info_dict['dlttq']:,.0f}")
    print(f"\nDefault Frontier (Linear Interpolation/Extrapolation):")
    print(f"  Slope: ${info_dict['slope']:,.0f} per year")
    print(f"\nDefault Points at Key Maturities:")
    
    for T in [0, 0.5, 1, 2, 5, 10, 15, 20, 25, 30]:
        D_T = info_dict['default_point_func'](T)
        print(f"  T={T:5.1f} years: D(T) = ${D_T:,.0f}")
    
    print(f"\n✓ Default frontier constructed successfully")
    print(f"✓ Linear relationship with slope: ${info_dict['slope']:,.0f}/year")
