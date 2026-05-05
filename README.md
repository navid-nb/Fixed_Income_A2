# Fixed Income — Structural Credit Risk & Affine Spread Models

Two-part assignment applying structural and reduced-form credit risk models to real corporate bond data. Part 1 uses the Merton model to derive the credit spread term structure for Johnson & Johnson. Part 2 calibrates the Duffee (1999) two-factor affine model to AA corporate bond yields and prices a callable bond via finite differences.

---

## Methods & Models

### Part 1 — Merton Structural Model: Johnson & Johnson Credit Spreads

**1. Debt Construction & Default Frontier**
Built a daily debt liability series L_t = DLC_t + 0.5 × DLTT_t from quarterly Compustat data (2024Q4–2025Q4) using linear interpolation. Constructed the default frontier across maturities (0–30 years) via linear inter/extrapolation between the 1-year default point (L_t) and 20-year default point (DLTT_t).

**2. Iterative Asset Value & Volatility Estimation (Merton)**
Applied the Merton (1974) iterative approach treating equity as a European call on firm assets. Used daily market capitalization (CRSP) and risk-free rates (St. Louis Fed 1-year ZCY) to jointly estimate the daily asset value V_t and asset volatility σ_V through repeated BSM inversion until convergence (converged in 1 iteration; σ_V = 18.4% annualized for J&J).

**3. Merton Credit Spread Term Structure**
Priced defaultable zero-coupon bonds under the Merton model for each horizon using the estimated V, σ_V, and the maturity-specific default point. Computed the term structure of credit spreads up to 30 years against St. Louis Fed zero-coupon yields as of January 2, 2026.

---

### Part 2 — Duffee (1999) Affine Model: AA Corporate Bonds (February 2026)

**1. Credit Spread Extraction**
Computed credit spreads for 11 maturities (0.5–30 years) by differencing observed AA corporate zero-coupon yields (St. Louis Fed "high quality market" series) against risk-free NSS zero-coupon yields from the Fed as of February 27, 2026.

**2. Duffee (1999) Two-Factor Affine Calibration**
Calibrated the Duffee (1999) model where the total discount rate is:

$$\lambda_t = \alpha + \beta r_t + s_t, \quad r_t \sim \text{CIR},\quad s_t \sim \text{CIR (independent)}$$

Derived the closed-form defaultable ZCB price by factorizing expectations using the CIR affine structure and a linear change of measure (scaling r_t by (1+β)). Two-step calibration: (1) fit CIR to 11 risk-free yields (RMSE = 15.3 bps); (2) fit Duffee yield Y(T) to 11 AA yields (RMSE = 7.3 bps). Calibrated β = −0.91, confirming negative correlation between credit spreads and interest rate levels.

**3. Callable Bond Pricing via 2D Explicit Finite Differences**
Priced a 5-year 4% semi-annual callable-at-par corporate bond ($1M face) using an explicit finite difference scheme on the 2D state space (r_t, s_t). Applied CFL stability condition for time-stepping, handled coupon payments and early call constraints at each step. Callable bond price: $971,024 (97.10% of par); non-callable price: $986,229 (98.62% of par); call option value: $15,205.

**4. YTM Comparison & Option-Adjusted Spread**
Computed yield-to-maturity for both the callable (4.66%) and non-callable (4.31%) bonds via Brent's method. OAS = −35 bps, reflecting the value of the issuer's call option transferred from bondholder to issuer.

---

## Key Files

| File | Description |
|------|-------------|
| [`Fixed_Income_Assignment.ipynb`](Fixed_Income_Assignment.ipynb) | Main notebook — full pipeline for both parts with code, outputs, and analysis |
| [`report.pdf`](report.pdf) | Written report with derivations and results |
| [`src/merton_model.py`](src/merton_model.py) | Merton model credit spread term structure |
| [`src/iterative_approach.py`](src/iterative_approach.py) | Iterative asset value and volatility estimation |
| [`src/default_frontier.py`](src/default_frontier.py) | Default frontier construction |
| [`src/duffee_calibration.py`](src/duffee_calibration.py) | CIR and Duffee (1999) two-step calibration |
| [`src/yiled_curve.py`](src/yiled_curve.py) | NSS zero-coupon yield loading |

**Data:** Compustat (quarterly debt), CRSP (daily market cap), St. Louis Fed NSS coefficients (`feds200628.csv`), 1-year ZCY series (`THREEFY1.csv`)

---

## Tools & Libraries

Python · NumPy · pandas · SciPy (`brentq`, Differential Evolution) · RegularGridInterpolator · Matplotlib · WRDS (Compustat, CRSP) · St. Louis Federal Reserve (FRED)

---

## Setup

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook Fixed_Income_Assignment.ipynb
```

Set `redownload_data = False` to use the pre-saved datasets (no WRDS credentials required). Set to `True` to pull fresh data from WRDS.
