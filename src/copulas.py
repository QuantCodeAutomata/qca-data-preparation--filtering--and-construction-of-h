"""
Copula density functions and MLE for Gumbel, Joe, and Husler-Reiss families.
Used for tail dependence coefficient (TDC) estimation.

All copulas have upper tail dependence.
TDC formulas:
  Gumbel:      lambda_U = 2 - 2^(1/theta),  theta in [1, inf)
  Joe:         lambda_U = 2 - 2^(1/theta),  theta in [1, inf)
  HuslerReiss: lambda_U = 2 - 2*Phi(1/theta), theta in (0, inf)

Gumbel log-density derivation:
  t_u = -log u,  t_v = -log v,  A = t_u^theta + t_v^theta,  C = exp(-A^(1/theta))
  d2C/dudv = C * (t_u*t_v)^(theta-1) / (u*v) * A^(1/theta-2) * (A^(1/theta) + theta - 1)
  log c = -A^(1/theta) + (2/theta-2)*log A + (theta-1)*(log t_u + log t_v)
          + t_u + t_v + log(1 + (theta-1)*A^(-1/theta))

Joe log-density derivation (Joe 1997):
  p = 1-u,  q = 1-v,  B = p^theta + q^theta - (pq)^theta
  d2C/dudv = (pq)^(theta-1) * B^(1/theta-2) * (theta - 1 + B)
  log c = (theta-1)*(log p + log q) + (1/theta-2)*log B + log(theta-1+B)

Husler-Reiss CDF (verified boundary conditions C(u,1)=u, C(u,0)=0):
  t_u = -log u,  t_v = -log v
  a_u = 1/theta + theta/2 * log(t_u/t_v)   [paired with -t_u]
  a_v = 1/theta + theta/2 * log(t_v/t_u)   [paired with -t_v]
  C(u,v) = exp(-t_u*Phi(a_u) - t_v*Phi(a_v))
  Density computed via second-order central finite differences.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def clip_uniform(u: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Clip values to [eps, 1-eps] for numerical stability.

    Parameters
    ----------
    u : np.ndarray
        Array of values, nominally in (0, 1).
    eps : float
        Clipping tolerance (default 1e-10).

    Returns
    -------
    np.ndarray
        Clipped array with all values in [eps, 1-eps].
    """
    return np.clip(u, eps, 1.0 - eps)


def prob_integral_transform(x: np.ndarray) -> np.ndarray:
    """Empirical probability integral transform (PIT).

    Maps observations to approximate Uniform(0,1) marginals using
    scaled average ranks: u_i = rank(x_i) / (n + 1).

    Parameters
    ----------
    x : np.ndarray
        1-D array of observations.

    Returns
    -------
    np.ndarray
        Array of uniform scores in (0, 1).
    """
    return rankdata(x, method='average') / (len(x) + 1)


# ─────────────────────────────────────────────────────────────────────────────
# Gumbel copula
# ─────────────────────────────────────────────────────────────────────────────

def gumbel_log_density(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Log-density of the Gumbel (Gumbel–Hougaard) copula.

    Parameters
    ----------
    u, v : np.ndarray
        Uniform(0,1) marginals, already clipped via clip_uniform.
    theta : float
        Dependence parameter in [1, inf).  theta=1 gives independence.

    Returns
    -------
    np.ndarray
        Element-wise log-density values; -inf where computation fails.

    Notes
    -----
    Derivation:
        A = t_u^theta + t_v^theta,  t_x = -log x
        log c = -A^{1/theta}
                + (2/theta - 2)*log A
                + (theta-1)*(log t_u + log t_v)
                + t_u + t_v
                + log(1 + (theta - 1)*A^{-1/theta})
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    t_u = -np.log(u)   # t_u = -log u  (positive for u in (0,1))
    t_v = -np.log(v)

    A = t_u**theta + t_v**theta
    A1th = A ** (1.0 / theta)          # A^{1/theta}

    log_c = (
        -A1th
        + (2.0 / theta - 2.0) * np.log(A)
        + (theta - 1.0) * (np.log(t_u) + np.log(t_v))
        + t_u + t_v                    # equivalent to -log(u) - log(v)
        + np.log(1.0 + (theta - 1.0) * A ** (-1.0 / theta))
    )

    # Guard against NaN or -inf propagation from edge inputs
    log_c = np.where(np.isfinite(log_c), log_c, -np.inf)
    return log_c


# ─────────────────────────────────────────────────────────────────────────────
# Joe copula
# ─────────────────────────────────────────────────────────────────────────────

def joe_log_density(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Log-density of the Joe copula.

    Parameters
    ----------
    u, v : np.ndarray
        Uniform(0,1) marginals, already clipped via clip_uniform.
    theta : float
        Dependence parameter in [1, inf).  theta=1 gives independence.

    Returns
    -------
    np.ndarray
        Element-wise log-density values; -inf where computation fails.

    Notes
    -----
    CDF: C(u,v) = 1 - B^{1/theta},  B = p^theta + q^theta - (pq)^theta
    where p = 1-u, q = 1-v.

    Analytical density derivation (via mixed partial of C):
        d^2C/dudv = (pq)^{theta-1} * B^{1/theta-2} * (theta - 1 + B)
        log c = (theta-1)*(log p + log q) + (1/theta - 2)*log B + log(theta-1+B)

    Verified: at theta=1, inner = 0+B gives log c = -log B + log B = 0, so c=1. ✓
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    p = 1.0 - u
    q = 1.0 - v

    pth = p ** theta
    qth = q ** theta
    B = pth + qth - (p * q) ** theta

    inner = (theta - 1.0) + B          # theta - 1 + B  (always > 0 for theta>=1, B>0)

    log_c = (
        (theta - 1.0) * (np.log(p) + np.log(q))
        + (1.0 / theta - 2.0) * np.log(B)
        + np.log(inner)
    )

    log_c = np.where(np.isfinite(log_c), log_c, -np.inf)
    return log_c


# ─────────────────────────────────────────────────────────────────────────────
# Husler-Reiss copula
# ─────────────────────────────────────────────────────────────────────────────

def _husler_reiss_cdf(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Husler-Reiss bivariate extreme-value copula CDF.

    Parameters
    ----------
    u, v : np.ndarray
        Values in (0, 1).
    theta : float
        Dependence parameter in (0, inf).  theta→0 approaches independence;
        theta→inf approaches comonotonicity.

    Returns
    -------
    np.ndarray
        C(u, v; theta) in (0, 1].

    Notes
    -----
    Formula (satisfies C(u,1)=u and C(u,0)=0):
        t_u = -log u,  t_v = -log v
        a_u = 1/theta + (theta/2)*log(t_u/t_v)   [paired with -t_u]
        a_v = 1/theta + (theta/2)*log(t_v/t_u)   [paired with -t_v]
        C = exp(-t_u*Phi(a_u) - t_v*Phi(a_v))
    where Phi is the standard normal CDF.
    """
    eps = 1e-15
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    tu = -np.log(np.clip(u, eps, 1.0 - eps))
    tv = -np.log(np.clip(v, eps, 1.0 - eps))

    # Avoid division by zero when tu or tv is 0
    safe_tu = np.where(tu <= 0.0, eps, tu)
    safe_tv = np.where(tv <= 0.0, eps, tv)

    # a_u pairs with -t_u; uses log(t_u/t_v)
    a_u = 1.0 / theta + 0.5 * theta * np.log(np.clip(safe_tu / safe_tv, eps, None))
    # a_v pairs with -t_v; uses log(t_v/t_u)
    a_v = 1.0 / theta + 0.5 * theta * np.log(np.clip(safe_tv / safe_tu, eps, None))

    log_C = np.where(
        tu <= 0.0, np.log(np.clip(v, eps, None)),
        np.where(
            tv <= 0.0, np.log(np.clip(u, eps, None)),
            -tu * norm.cdf(a_u) - tv * norm.cdf(a_v),
        ),
    )
    return np.exp(log_C)


def husler_reiss_log_density(
    u: np.ndarray, v: np.ndarray, theta: float, h: float = 1e-5
) -> np.ndarray:
    """Log-density of the Husler-Reiss copula via central finite differences.

    Parameters
    ----------
    u, v : np.ndarray
        Uniform(0,1) marginals, already clipped via clip_uniform.
    theta : float
        Dependence parameter in (0, inf).
    h : float
        Finite-difference step size (default 1e-5).

    Returns
    -------
    np.ndarray
        Element-wise log-density values; -inf where density <= 0.

    Notes
    -----
    Uses the second-order central mixed partial:
        c(u,v) ≈ [C(u+h,v+h) - C(u+h,v-h) - C(u-h,v+h) + C(u-h,v-h)] / (4h^2)
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    density = (
        _husler_reiss_cdf(u + h, v + h, theta)
        - _husler_reiss_cdf(u + h, v - h, theta)
        - _husler_reiss_cdf(u - h, v + h, theta)
        + _husler_reiss_cdf(u - h, v - h, theta)
    ) / (4.0 * h ** 2)

    log_c = np.where(density > 0.0, np.log(density), -np.inf)
    return log_c


# ─────────────────────────────────────────────────────────────────────────────
# TDC formulas
# ─────────────────────────────────────────────────────────────────────────────

def tdc_gumbel(theta: float) -> float:
    """Upper tail dependence coefficient for the Gumbel copula.

    Parameters
    ----------
    theta : float
        Gumbel parameter in [1, inf).

    Returns
    -------
    float
        lambda_U = 2 - 2^(1/theta).
    """
    return 2.0 - 2.0 ** (1.0 / theta)


def tdc_joe(theta: float) -> float:
    """Upper tail dependence coefficient for the Joe copula.

    Parameters
    ----------
    theta : float
        Joe parameter in [1, inf).

    Returns
    -------
    float
        lambda_U = 2 - 2^(1/theta).
    """
    return 2.0 - 2.0 ** (1.0 / theta)


def tdc_husler_reiss(theta: float) -> float:
    """Upper tail dependence coefficient for the Husler-Reiss copula.

    Parameters
    ----------
    theta : float
        Husler-Reiss parameter in (0, inf).

    Returns
    -------
    float
        lambda_U = 2 - 2*Phi(1/theta).
    """
    return 2.0 - 2.0 * norm.cdf(1.0 / theta)


# ─────────────────────────────────────────────────────────────────────────────
# MLE fitting
# ─────────────────────────────────────────────────────────────────────────────

def fit_copula_mle(
    u: np.ndarray,
    v: np.ndarray,
    copula: str,
    theta_init: float = 2.0,
) -> dict:
    """Fit a copula by maximum likelihood estimation.

    Uses scipy.optimize.minimize_scalar with the bounded method over a
    compact interval for numerical stability.

    Parameters
    ----------
    u, v : np.ndarray
        Paired uniform(0,1) observations (empirical PIT scores).
    copula : str
        One of 'gumbel', 'joe', or 'husler_reiss'.
    theta_init : float
        Initial guess (unused by minimize_scalar but kept for API consistency).

    Returns
    -------
    dict with keys:
        theta          : float  — MLE estimate (nan on failure)
        tdc            : float  — Tail dependence coefficient (nan on failure)
        success        : bool   — Whether optimisation converged
        log_likelihood : float  — Value of log-likelihood at MLE (nan on failure)
    """
    u = clip_uniform(np.asarray(u, dtype=float))
    v = clip_uniform(np.asarray(v, dtype=float))

    if copula == 'gumbel':
        log_dens_fn = gumbel_log_density
        tdc_fn = tdc_gumbel
        bounds = (1.0001, 50.0)
    elif copula == 'joe':
        log_dens_fn = joe_log_density
        tdc_fn = tdc_joe
        bounds = (1.0001, 50.0)
    elif copula == 'husler_reiss':
        log_dens_fn = husler_reiss_log_density
        tdc_fn = tdc_husler_reiss
        bounds = (0.0001, 50.0)
    else:
        raise ValueError(f"Unknown copula '{copula}'. Choose from 'gumbel', 'joe', 'husler_reiss'.")

    def neg_log_lik(theta: float) -> float:
        ll = log_dens_fn(u, v, theta)
        valid = ll[np.isfinite(ll)]
        return -valid.sum() if len(valid) > 0 else np.inf

    failure = {'theta': np.nan, 'tdc': np.nan, 'success': False, 'log_likelihood': np.nan}

    try:
        lo, hi = bounds

        # Coarse grid search on a log-scale to locate the approximate minimum.
        # This guards against Brent's algorithm missing a minimum near a bound.
        grid = np.logspace(np.log10(lo), np.log10(hi), 30)
        nll_grid = np.array([neg_log_lik(t) for t in grid])
        best_idx = int(np.argmin(nll_grid))

        # Narrow the Brent refinement window around the best grid point.
        lo_ref = grid[max(best_idx - 1, 0)]
        hi_ref = grid[min(best_idx + 1, len(grid) - 1)]
        if lo_ref >= hi_ref:
            lo_ref, hi_ref = lo, hi

        result = minimize_scalar(neg_log_lik, bounds=(lo_ref, hi_ref), method='bounded')

        if not np.isfinite(result.fun):
            return failure

        theta_hat = float(result.x)
        ll_hat = -float(result.fun)
        if not np.isfinite(theta_hat) or not np.isfinite(ll_hat):
            return failure
        return {
            'theta': theta_hat,
            'tdc': tdc_fn(theta_hat),
            'success': True,
            'log_likelihood': ll_hat,
        }
    except Exception:
        return failure


# ─────────────────────────────────────────────────────────────────────────────
# Falk-Michel independence test
# ─────────────────────────────────────────────────────────────────────────────

def falk_michel_test(
    u: np.ndarray,
    v: np.ndarray,
    threshold_pct: float = 0.90,
) -> dict:
    """Falk and Michel (2006) nonparametric test for upper tail independence.

    Tests H0: upper tail independence against H1: positive tail dependence.
    Observations with both marginals in the upper (1 - threshold_pct) fraction
    are selected; the standardised statistic NP is compared to N(0,1).

    Parameters
    ----------
    u, v : np.ndarray
        Uniform(0,1) margins (empirical PIT scores).
    threshold_pct : float
        Upper-tail threshold percentile (0.90 selects top 10%, 0.95 top 5%).

    Returns
    -------
    dict with keys:
        m          : int   — Number of joint upper-tail observations
        NP         : float — Raw test statistic sum(-2*log W_i)
        z_NP       : float — Standardised statistic (NP - m) / sqrt(2*m)
        p_value    : float — One-sided p-value (reject for large z_NP)
        reject_H0  : bool  — True if p_value < 0.05

    Notes
    -----
    Steps:
    1. Convert to exponential: E_j = -log(u_j), so E_j ~ Exp(1).
    2. Threshold on exponential scale: c = -log(threshold_pct).
       For upper tail of Uniform, U > threshold_pct iff E = -log U < -log(threshold_pct).
    3. Select joint upper-tail obs: E_1 < c AND E_2 < c.
    4. Normalised statistic W_i = (E_1_i + E_2_i) / (2*c).
    5. NP = sum(-2 * log(W_i)).
    6. For threshold_pct in [0.80, 0.99], U_i | U_i > threshold_pct is approximately
       Uniform(threshold_pct, 1), making W_i approximately Triangular(0, 1) under H0.
       The exact null moments of -2*log(W) for W ~ Triangular(0, 1) are:
           μ₀ = -2 * E[log W] = 1.6137     (analytically derived)
           σ₀ = sqrt(Var[-2*log W]) = 1.0757
       Standardised: z_NP = (NP - μ₀*m) / (σ₀*sqrt(m))
    7. p_value = 1 - Phi(z_NP) (one-sided upper-tail test).
    """
    # Null-distribution constants for W ~ Triangular(0, 1)
    # E[-2*log(W)] and sqrt(Var[-2*log(W)]) derived analytically.
    _MU0 = 1.6137   # E_H0[-2*log(W_i)]
    _SIG0 = 1.0757  # sqrt(Var_H0[-2*log(W_i)])

    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    E1 = -np.log(clip_uniform(u))
    E2 = -np.log(clip_uniform(v))

    # Threshold on the exponential scale: U > threshold_pct ↔ E < -log(threshold_pct)
    c_exp = -np.log(threshold_pct)

    mask = (E1 < c_exp) & (E2 < c_exp)
    m = int(mask.sum())

    if m < 2:
        return {
            'm': m,
            'NP': np.nan,
            'z_NP': np.nan,
            'p_value': np.nan,
            'reject_H0': False,
        }

    W = (E1[mask] + E2[mask]) / (2.0 * c_exp)
    W = np.clip(W, 1e-15, None)          # guard log(0)

    NP = float(np.sum(-2.0 * np.log(W)))
    z_NP = (NP - _MU0 * m) / (_SIG0 * np.sqrt(m))
    p_value = float(1.0 - norm.cdf(z_NP))

    return {
        'm': m,
        'NP': NP,
        'z_NP': z_NP,
        'p_value': p_value,
        'reject_H0': p_value < 0.05,
    }
