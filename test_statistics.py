import math

import pandas as pd
import pytest

from metrics import (
    comparison,
    drawdown,
    historical_risk,
    horizon_returns,
    leveraged_return,
    return_metrics,
)


def test_returns_benchmark_and_leveraged_compounding():
    dates = pd.date_range("2025-01-01", periods=25, freq="B")
    price = pd.Series(range(100, 125), index=dates)
    benchmark = pd.Series([100] * len(price), index=dates)
    assert horizon_returns(price)["5D"] == pytest.approx(124 / 119 - 1)
    assert horizon_returns(price)["60D"] is None
    assert comparison(price, benchmark)["Relative performance"].iloc[-1] == pytest.approx(0.24)
    assert leveraged_return(pd.Series([0.10, -0.10]), 3) == pytest.approx(-0.09)
    assert leveraged_return(pd.Series([-0.40, 0.60]), 3) == -1


def test_drawdown_risk_and_sharpe():
    equity = pd.Series([100, 125, 100, 110])
    assert drawdown(equity).min() == pytest.approx(-0.20)
    returns = pd.Series([0.02, 0.04, -0.01])
    stats = return_metrics(returns, equity, pd.Series([0.1, -0.02]), trade_pnl=pd.Series([10, -20]))
    assert stats["Sharpe"] == pytest.approx(returns.mean() / returns.std() * math.sqrt(252))
    assert stats["Profit factor"] == 0.5
    assert stats["Mean trade"] == pytest.approx(0.04)
    assert historical_risk(returns)["VaR"] is None
    risk = historical_risk(pd.Series([-0.05] + [0.01] * 99))
    assert risk["Expected shortfall"] > 0
