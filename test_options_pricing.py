import numpy as np
import pytest

from options_pricing import (black_scholes, binomial_tree, monte_carlo, greeks,
                             implied_volatility)

P = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


def test_black_scholes_reference_value():
    # Textbook value: call = 10.4506, put = 5.5735
    assert black_scholes(**P, option="call") == pytest.approx(10.4506, abs=1e-3)
    assert black_scholes(**P, option="put") == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    c, p = black_scholes(**P, option="call"), black_scholes(**P, option="put")
    assert c - p == pytest.approx(P["S"] - P["K"] * np.exp(-P["r"] * P["T"]), abs=1e-8)


def test_binomial_converges_to_black_scholes():
    assert binomial_tree(**P, option="call", steps=1000) == pytest.approx(
        black_scholes(**P, option="call"), abs=1e-2)


def test_american_put_at_least_european():
    assert binomial_tree(**P, option="put", steps=300, american=True) >= binomial_tree(
        **P, option="put", steps=300)


def test_monte_carlo_within_error_band():
    price, se = monte_carlo(**P, option="call")
    assert abs(price - black_scholes(**P, option="call")) < 4 * se


def test_greeks_match_finite_differences():
    g, h = greeks(**P, option="call"), 1e-4
    up = black_scholes(**{**P, "S": P["S"] + h}, option="call")
    dn = black_scholes(**{**P, "S": P["S"] - h}, option="call")
    mid = black_scholes(**P, option="call")
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), abs=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * mid + dn) / h**2, abs=1e-3)


def test_implied_vol_roundtrip():
    price = black_scholes(**P, option="call")
    iv = implied_volatility(price, P["S"], P["K"], P["T"], P["r"], "call")
    assert iv == pytest.approx(P["sigma"], abs=1e-6)
