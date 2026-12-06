"""Pricing of European options: Black-Scholes, binomial tree (CRR), Monte Carlo, and Greeks.

All functions use public textbook formulas only.
Parameters: S spot, K strike, T maturity in years, r risk-free rate,
sigma volatility, q continuous dividend yield, option 'call' or 'put'.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _check(option: str) -> None:
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")


def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def black_scholes(S, K, T, r, sigma, option="call", q=0.0) -> float:
    """Closed-form Black-Scholes-Merton price."""
    _check(option)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def binomial_tree(S, K, T, r, sigma, option="call", q=0.0, steps=500, american=False) -> float:
    """Cox-Ross-Rubinstein binomial tree (European by default, American optional)."""
    _check(option)
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    ST = S * u ** (steps - j) * d**j
    values = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            j = np.arange(i + 1)
            Si = S * u ** (i - j) * d**j
            exercise = np.maximum(Si - K, 0.0) if option == "call" else np.maximum(K - Si, 0.0)
            values = np.maximum(values, exercise)
    return float(values[0])


def monte_carlo(S, K, T, r, sigma, option="call", q=0.0, n_paths=200_000, seed=42):
    """Monte Carlo price with antithetic variates. Returns (price, standard_error)."""
    _check(option)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    ST = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    payoff = np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)
    disc = np.exp(-r * T) * payoff
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(len(disc)))


def greeks(S, K, T, r, sigma, option="call", q=0.0) -> dict:
    """Analytical Black-Scholes Greeks. Vega is per 1.00 of vol, theta per year, rho per 1.00 of rate."""
    _check(option)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf = norm.pdf(d1)
    eq, er = np.exp(-q * T), np.exp(-r * T)
    gamma = eq * pdf / (S * sigma * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T)
    if option == "call":
        delta = eq * norm.cdf(d1)
        theta = (-S * eq * pdf * sigma / (2 * np.sqrt(T))
                 - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1))
        rho = K * T * er * norm.cdf(d2)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = (-S * eq * pdf * sigma / (2 * np.sqrt(T))
                 + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1))
        rho = -K * T * er * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_volatility(price, S, K, T, r, option="call", q=0.0, lo=1e-6, hi=5.0, tol=1e-10) -> float:
    """Implied volatility by bisection on the Black-Scholes price."""
    _check(option)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if black_scholes(S, K, T, r, mid, option, q) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
