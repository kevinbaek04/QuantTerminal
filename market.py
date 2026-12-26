"""Repeatable, fictitious prices for the public demo."""

import numpy as np
import pandas as pd

from indicators import ema, rsi

SCENARIOS = {"Range-bound": 71, "Downtrend": 24, "Volatile": 31}
RULES = ["EMA crossover", "Range breakout", "RSI recovery"]


def sample(scenario, sessions=252):
    rng = np.random.default_rng(SCENARIOS[scenario])
    days = pd.bdate_range("2025-01-02", periods=sessions)
    volatility = 0.028 if scenario == "Volatile" else 0.012
    change = rng.normal(0.0006, volatility, sessions)
    if scenario == "Range-bound":
        for i in range(1, sessions):
            change[i] -= 0.09 * change[:i].sum()
    close = 100 * np.exp(change.cumsum())
    opening = np.r_[100, close[:-1]] * np.exp(rng.normal(0, volatility / 3, sessions))
    wick = np.abs(rng.normal(0, volatility / 2, (2, sessions)))
    return pd.DataFrame(
        {
            "open": opening,
            "high": np.maximum(opening, close) * np.exp(wick[0]),
            "low": np.minimum(opening, close) * np.exp(-wick[1]),
            "close": close,
            "volume": rng.integers(100_000, 1_000_000, sessions),
        },
        index=days,
    )


def signal(bars, rule, window):
    """Return a decision at the close and price overlays for the chart."""
    close = bars.close
    if rule == "EMA crossover":
        fast, slow = ema(close, window), ema(close, 3 * window)
        return (
            (fast > slow) & (fast.shift() <= slow.shift()),
            {f"EMA {window}": fast, f"EMA {3 * window}": slow},
        )
    if rule == "Range breakout":
        level = bars.high.shift().rolling(window).max()
        return close > level, {f"Prior {window}-day high": level}
    if rule == "RSI recovery":
        strength = rsi(close, window)
        return (strength > 30) & (strength.shift() <= 30), {}
    raise ValueError("Unknown rule")
