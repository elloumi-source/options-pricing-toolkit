# options-pricing-toolkit

Python toolkit for pricing European options and computing their Greeks, built from public textbook formulas only.

## What it does
- **Black-Scholes-Merton** closed-form pricing (with continuous dividend yield)
- **Binomial tree** (Cox-Ross-Rubinstein), European and American
- **Monte Carlo** pricing with antithetic variates and standard error
- **Greeks**: delta, gamma, vega, theta, rho (analytical)
- **Implied volatility** by bisection

## Quick start
```bash
pip install -r requirements.txt
python demo.py          # prints prices and saves convergence.png / greeks.png
pytest                  # runs the tests
```

```python
from options_pricing import black_scholes, binomial_tree, monte_carlo, greeks

black_scholes(100, 100, 1, 0.05, 0.20, "call")      # 10.4506
binomial_tree(100, 100, 1, 0.05, 0.20, "call")      # 10.4466 (500 steps)
monte_carlo(100, 100, 1, 0.05, 0.20, "call")        # (price, standard error)
greeks(100, 100, 1, 0.05, 0.20, "call")             # dict of Greeks
```

## Results
At-the-money call (S = K = 100, T = 1y, r = 5%, sigma = 20%):

| Method | Price |
|---|---|
| Black-Scholes | 10.4506 |
| Binomial tree (500 steps) | 10.4466 |
| Monte Carlo (200,000 paths) | 10.4763 (std. error 0.033) |

The binomial price converges to Black-Scholes as steps increase:

![Binomial convergence](convergence.png)

Greeks of the call as a function of spot:

![Greeks](greeks.png)

## Tests
Seven tests check: reference Black-Scholes values, put-call parity, binomial convergence, American put >= European put, Monte Carlo within its error band, Greeks against finite differences, and implied volatility round-trip.

## Limitations
- Constant volatility and interest rate (no smile, no stochastic volatility)
- Vanilla options only (no barrier or Asian payoffs yet)
- Educational use: not intended for production trading

## Tech
Python, NumPy, SciPy, Matplotlib, pytest
