"""Return, volatility and inference conventions shared across pages."""

import math

import numpy as np
import pandas as pd
from scipy.stats import t


def finite(value):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def performance_price(bars: pd.DataFrame) -> pd.Series:
    """Use one consistent close convention across the complete sample."""
    adjusted = bars.get("adj_close")
    if adjusted is not None and adjusted.notna().all() and (adjusted > 0).all():
        price = adjusted
    else:
        price = bars.close
    if not bars.empty and "exchange" in bars and bars["exchange"].iloc[-1] == "CCC":
        price = price.copy()
        price.attrs["session_timezone"] = "UTC"
    return price


def session_series(series: pd.Series) -> pd.Series:
    result = series.copy()
    if isinstance(result.index, pd.DatetimeIndex) and result.index.tz is not None:
        result.index = (
            result.index.tz_convert(series.attrs.get("session_timezone", "America/New_York"))
            .tz_localize(None)
            .normalize()
        )
    return result.loc[~result.index.duplicated(keep="last")].sort_index()


def horizon_returns(series: pd.Series) -> dict:
    clean = session_series(series).dropna()
    if clean.empty:
        return {}
    end = clean.iloc[-1]
    returns = {
        f"{n}D": finite(end / clean.iloc[-n - 1] - 1) if len(clean) > n else None
        for n in (1, 5, 10, 20, 60, 252)
    }
    prior = clean.loc[clean.index.year < clean.index[-1].year]
    returns["YTD"] = finite(end / prior.iloc[-1] - 1) if not prior.empty else None
    returns["1Y"] = returns.pop("252D")
    return returns


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak.where(peak > 0) - 1


def volatility(returns: pd.Series, periods: int = 252, window: int = 20):
    rolling = returns.rolling(window)
    return pd.DataFrame(
        {
            "Daily volatility": rolling.std(),
            "Annualized volatility": rolling.std() * np.sqrt(periods),
            "Annualized downside deviation": returns.clip(upper=0)
            .pow(2)
            .rolling(window)
            .mean()
            .pow(0.5)
            * np.sqrt(periods),
        }
    )


def comparison(series: pd.Series, benchmark: pd.Series, window: int = 60) -> pd.DataFrame:
    aligned = pd.concat(
        [session_series(series).rename("Asset"), session_series(benchmark).rename("Benchmark")],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        return aligned
    returns = aligned.pct_change()
    normalized = aligned / aligned.iloc[0] * 100
    normalized["Relative performance"] = normalized.Asset / normalized.Benchmark - 1
    normalized["Rolling beta"] = returns.Asset.rolling(window).cov(
        returns.Benchmark
    ) / returns.Benchmark.rolling(window).var().replace(0, np.nan)
    normalized["Rolling correlation"] = returns.Asset.rolling(window).corr(returns.Benchmark)
    normalized["Rolling volatility"] = returns.Asset.rolling(window).std() * np.sqrt(252)
    return normalized.replace([np.inf, -np.inf], np.nan)


def profit_factor(trade_pnl: pd.Series) -> float | None:
    losses = -trade_pnl[trade_pnl < 0].sum()
    return finite(trade_pnl[trade_pnl > 0].sum() / losses) if losses > 0 else None


def return_metrics(
    returns: pd.Series,
    equity: pd.Series,
    trades: pd.Series,
    periods: int = 252,
    *,
    trade_pnl: pd.Series | None = None,
) -> dict:
    returns, trades = returns.dropna(), trades.dropna()
    gains, losses = trades[trades > 0], trades[trades < 0]
    sigma = returns.std()
    downside = np.sqrt(returns.clip(upper=0).pow(2).mean())
    total = (
        finite(equity.iloc[-1] / equity.iloc[0] - 1)
        if len(equity) > 1 and equity.iloc[0] > 0
        else None
    )
    return {
        "Observations": len(returns),
        "Trades": len(trades),
        "Total return": total,
        "Annualized return": finite((1 + total) ** (periods / len(returns)) - 1)
        if total is not None and len(returns) >= periods
        else None,
        "Mean trade": finite(trades.mean()),
        "Median trade": finite(trades.median()),
        "Win rate": finite((trades > 0).mean()),
        "Average win": finite(gains.mean()),
        "Average loss": finite(losses.mean()),
        "Expectancy": finite(trades.mean()),
        "Profit factor": profit_factor(trade_pnl) if trade_pnl is not None else None,
        "Sharpe": finite(returns.mean() / sigma * np.sqrt(periods)) if sigma > 0 else None,
        "Sortino": finite(returns.mean() / downside * np.sqrt(periods)) if downside > 0 else None,
        "Maximum drawdown": finite(drawdown(equity).min()),
    }


def mean_interval(sample: pd.Series, confidence: float = 0.95):
    sample = sample.dropna()
    if len(sample) < 2:
        return None, None
    center = sample.mean()
    offset = t.ppf((1 + confidence) / 2, len(sample) - 1) * sample.std() / np.sqrt(len(sample))
    return finite(center - offset), finite(center + offset)


def leveraged_return(daily: pd.Series, leverage: float) -> float:
    factors = 1 + leverage * daily.dropna()
    if (factors <= 0).any():
        return -1.0
    return float(factors.prod() - 1)


def historical_risk(returns: pd.Series, alpha: float = 0.05, minimum: int = 100) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("Tail probability must be between zero and one.")
    values = returns.dropna().sort_values()
    if len(values) < minimum:
        return {"Observations": len(values), "VaR": None, "Expected shortfall": None}
    quantile = values.quantile(alpha)
    tail_size = alpha * len(values)
    complete = int(tail_size)
    tail_mean = (
        values.iloc[:complete].sum() + (tail_size - complete) * values.iloc[complete]
    ) / tail_size
    return {
        "Observations": len(values),
        "VaR": max(0, -float(quantile)),
        "Expected shortfall": max(0, -float(tail_mean)),
    }
