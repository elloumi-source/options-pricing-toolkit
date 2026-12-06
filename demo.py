"""Compare the three pricing methods and plot the Greeks."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from options_pricing import black_scholes, binomial_tree, monte_carlo, greeks

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

bs = black_scholes(S, K, T, r, sigma, "call")
mc, se = monte_carlo(S, K, T, r, sigma, "call")
print(f"Black-Scholes : {bs:.4f}")
print(f"Binomial (500): {binomial_tree(S, K, T, r, sigma, 'call', steps=500):.4f}")
print(f"Monte Carlo   : {mc:.4f} (std error {se:.4f})")

# 1) Binomial convergence towards Black-Scholes
steps = np.arange(10, 501, 10)
errors = [abs(binomial_tree(S, K, T, r, sigma, "call", steps=int(n)) - bs) for n in steps]
plt.figure(figsize=(6, 4))
plt.plot(steps, errors)
plt.xlabel("Number of steps")
plt.ylabel("|Binomial - Black-Scholes|")
plt.title("Convergence of the binomial tree")
plt.tight_layout()
plt.savefig("convergence.png", dpi=150)

# 2) Greeks as a function of spot
spots = np.linspace(60, 140, 200)
names = ["delta", "gamma", "vega", "theta"]
fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, name in zip(axes.ravel(), names):
    ax.plot(spots, [greeks(s, K, T, r, sigma, "call")[name] for s in spots])
    ax.set_title(name.capitalize())
    ax.set_xlabel("Spot")
fig.tight_layout()
fig.savefig("greeks.png", dpi=150)
