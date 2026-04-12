"""Duffee (1999) Model Calibration Functions"""
import json
import numpy as np
from scipy.optimize import differential_evolution


def cir_AB(T, kappa, theta, sigma):
    """CIR bond price coefficients: P = A(T) * exp(-B(T) * x0)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    h = np.sqrt(kappa**2 + 2.0 * sigma**2)
    eh = np.exp(h * T)
    den = 2.0 * h + (kappa + h) * (eh - 1.0)
    den = np.maximum(den, 1e-300)
    log_A = (2.0 * kappa * theta / sigma**2) * (
        np.log(2.0 * h) + (kappa + h) * T / 2.0 - np.log(den)
    )
    A = np.exp(log_A)
    B = 2.0 * (eh - 1.0) / den
    return A, B


def cir_zcb(x0, kappa, theta, sigma, T):
    """CIR zero-coupon bond price P(0, T)."""
    A, B = cir_AB(T, kappa, theta, sigma)
    return np.squeeze(A * np.exp(-B * x0))


def cir_yield_func(x0, kappa, theta, sigma, T):
    """CIR zero-coupon yield y(T) = -log P / T, continuously compounded in decimal."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    P = cir_zcb(x0, kappa, theta, sigma, T)
    return np.squeeze(-np.log(np.maximum(P, 1e-300)) / np.maximum(T, 1e-14))


def duffee_zcb_price(T, r0, kappa_r, theta_r, sigma_r,
                     s0, kappa_s, theta_s, sigma_s, alpha, beta):
    """Duffee (1999) defaultable ZCB price; all rates in decimal; requires beta > -1."""
    if 1.0 + beta <= 0:
        raise ValueError("beta must satisfy beta > -1.")
    T = np.atleast_1d(np.asarray(T, dtype=float))
    r0_t = (1.0 + beta) * r0
    theta_t = (1.0 + beta) * theta_r
    sigma_t = np.sqrt(1.0 + beta) * sigma_r
    A_r, B_r = cir_AB(T, kappa_r, theta_t, sigma_t)
    A_s, B_s = cir_AB(T, kappa_s, theta_s, sigma_s)
    Pd = (np.exp(-alpha * T)
          * A_r * np.exp(-B_r * r0_t)
          * A_s * np.exp(-B_s * s0))
    return np.squeeze(Pd)


def duffee_yield_func(T, r0, kappa_r, theta_r, sigma_r,
                      s0, kappa_s, theta_s, sigma_s, alpha, beta):
    """Duffee (1999) defaultable yield Y(T), continuously compounded in decimal."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    Pd = duffee_zcb_price(T, r0, kappa_r, theta_r, sigma_r,
                          s0, kappa_s, theta_s, sigma_s, alpha, beta)
    return np.squeeze(-np.log(np.maximum(Pd, 1e-300)) / np.maximum(T, 1e-14))


def rf_objective(params, maturities, rf_yields, weights):
    """Weighted SSE for CIR fit to risk-free yields."""
    r0, kappa, theta, sigma = params

    if 2.0 * kappa * theta <= sigma**2:  # Feller condition
        return 1e10
    model = cir_yield_func(r0, kappa, theta, sigma, maturities)
    if not np.all(np.isfinite(model)):
        return 1e10
    return float(np.sum(weights * (model - rf_yields)**2))


def aa_objective(params, maturities, aa_yields, weights,
                 r0, kappa_r, theta_r, sigma_r):
    """Weighted SSE for Duffee Y(T) fit to AA yields."""
    s0, kappa_s, theta_s, sigma_s, alpha, beta = params

    if 2.0 * kappa_s * theta_s <= sigma_s**2:  # Feller condition
        return 1e10
    try:
        model = duffee_yield_func(maturities,
                                  r0, kappa_r, theta_r, sigma_r,
                                  s0, kappa_s, theta_s, sigma_s, alpha, beta)
    except Exception:
        return 1e10
    if not np.all(np.isfinite(model)):
        return 1e10
    return float(np.sum(weights * (model - aa_yields)**2))


def calibrate_duffee(maturities, rf_yields, aa_yields, weight_type="equal"):
    """
    Calibrate Duffee (1999) model in two steps.
    
    Parameters
    ----------
    maturities : array
        Maturity points (in years)
    rf_yields : array
        Risk-free zero-coupon yields (decimal)
    aa_yields : array
        AA corporate bond yields (decimal)
    weight_type : str
        "equal" (uniform), "short" (1/t), or "long" (t)
    
    Returns
    -------
    dict
        Calibrated parameters and fit statistics
    """
    # Set weights
    if weight_type == "short":
        W = 1.0 / maturities
    elif weight_type == "long":
        W = maturities
    else:
        W = np.ones_like(maturities)
    
    # Bounds
    BOUNDS_RF = [
    (0.001, 0.100),   # r0:     current short rate, keep away from 0 for Feller stability
    (0.001, 1.000),   # kappa_r: mean reversion speed, wider upper end
    (0.001, 0.070),   # theta_r: long-run mean, typical risk-free range
    (0.005, 0.200),   # sigma_r: volatility, lower bound away from 0 for Feller
    ]

    BOUNDS_AA = [
    (0.001,  0.050),  # s0:      initial spread factor, allow up to 5%
    (0.001,  1.000),  # kappa_s: mean reversion speed, wider upper end
    (0.001,  0.070),  # theta_s: long-run spread mean, allow a bit higher
    (0.005,  0.200),  # sigma_s: spread volatility
    (-0.005, 0.030),  # alpha:   constant spread floor, allow slightly negative
    (-0.990, 1.000),  # beta:    only hard constraint is beta > -1
    ]
    
    # Step 1: RF calibration
    res_rf = differential_evolution(
        rf_objective, BOUNDS_RF, args=(maturities, rf_yields, W),
        seed=42, maxiter=10000, popsize=40, tol=1e-12, strategy="best1bin",
         recombination=0.8, polish=False, workers=-1, updating="deferred"
    )
    r0, kappa_r, theta_r, sigma_r = res_rf.x
    rf_fit = cir_yield_func(r0, kappa_r, theta_r, sigma_r, maturities)
    rf_rmse = np.sqrt(np.mean((rf_fit - rf_yields)**2)) * 10000
    
    # Step 2: AA calibration
    res_aa = differential_evolution(
        aa_objective, BOUNDS_AA,
        args=(maturities, aa_yields, W, r0, kappa_r, theta_r, sigma_r),
        seed=42, maxiter=10000, popsize=40, tol=1e-12, strategy="best1bin",
         recombination=0.8, polish=False, workers=-1 , updating="deferred"
    )
    s0, kappa_s, theta_s, sigma_s, alpha, beta = res_aa.x
    aa_fit = duffee_yield_func(maturities,
                               r0, kappa_r, theta_r, sigma_r,
                               s0, kappa_s, theta_s, sigma_s, alpha, beta)
    aa_rmse = np.sqrt(np.mean((aa_fit - aa_yields)**2)) * 10000
    
    return {
        "r0": r0, "kappa_r": kappa_r, "theta_r": theta_r, "sigma_r": sigma_r,
        "s0": s0, "kappa_s": kappa_s, "theta_s": theta_s, "sigma_s": sigma_s,
        "alpha": alpha, "beta": beta,
        "rf_fit": rf_fit, "aa_fit": aa_fit,
        "rf_rmse": rf_rmse, "aa_rmse": aa_rmse, "weight_type": weight_type,
        "rf_obj": res_rf.fun, "aa_obj": res_aa.fun
    }



