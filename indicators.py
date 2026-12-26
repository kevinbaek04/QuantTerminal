"""Causal indicators. All moving windows require their full warm-up."""

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def wilder(series: pd.Series, period: int) -> pd.Series:
    """Seed with the simple mean, then apply Wilder's 1/n recursion."""
    if period < 1:
        raise ValueError("Period must be positive.")
    output = np.full(len(series), np.nan)
    sample = []
    average = np.nan
    for index, value in enumerate(series.to_numpy(dtype=float)):
        if not np.isfinite(value):
            sample.clear()
            average = np.nan
            continue
        if np.isnan(average):
            sample.append(value)
            if len(sample) == period:
                average = float(np.mean(sample))
        else:
            average += (value - average) / period
        output[index] = average
    return pd.Series(output, index=series.index)


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    move = close.diff()
    gain, loss = wilder(move.clip(lower=0), period), wilder(-move.clip(upper=0), period)
    ratio = gain / loss
    return (100 - 100 / (1 + ratio)).mask((gain == 0) & (loss == 0), 50)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    if not 0 < fast < slow or signal < 1:
        raise ValueError("MACD requires 0 < fast < slow and a positive signal period.")
    line = ema(close, fast) - ema(close, slow)
    signal_line = ema(line, signal)
    return pd.DataFrame({"MACD": line, "Signal": signal_line, "Histogram": line - signal_line})


def true_range(bars: pd.DataFrame) -> pd.Series:
    previous = bars.close.shift()
    return pd.concat(
        [bars.high - bars.low, (bars.high - previous).abs(), (bars.low - previous).abs()], axis=1
    ).max(axis=1)


def atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    return wilder(true_range(bars), period)


def bollinger(close: pd.Series, period: int = 20, deviations: float = 2) -> pd.DataFrame:
    center = sma(close, period)
    spread = close.rolling(period).std(ddof=0) * deviations
    return pd.DataFrame(
        {"BB Lower": center - spread, "BB Middle": center, "BB Upper": center + spread}
    )


def relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    baseline = sma(volume.shift(), period)
    return volume / baseline.where(baseline > 0)


def vwap(bars: pd.DataFrame) -> pd.Series:
    crypto = "exchange" in bars and not bars.empty and bars["exchange"].iloc[-1] == "CCC"
    date = bars.index.tz_convert("UTC" if crypto else "America/New_York").date
    groups = [date, bars["session"]] if "session" in bars else date
    weighted = (bars.high + bars.low + bars.close) / 3 * bars.volume
    volume = bars.volume.groupby(groups).cumsum(skipna=False)
    return weighted.groupby(groups).cumsum(skipna=False) / volume.where(volume > 0)


def adx(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    up, down = bars.high.diff(), -bars.low.diff()
    positive = up.where((up > down) & (up > 0), 0).where(up.notna())
    negative = down.where((down > up) & (down > 0), 0).where(down.notna())
    average_range = atr(bars, period)
    plus = 100 * wilder(positive, period) / average_range.where(average_range > 0)
    minus = 100 * wilder(negative, period) / average_range.where(average_range > 0)
    dx = (100 * (plus - minus).abs() / (plus + minus)).mask((plus == 0) & (minus == 0), 0)
    return wilder(dx, period)


def stochastic(bars: pd.DataFrame, period: int = 14, smoothing: int = 3) -> pd.DataFrame:
    floor, ceiling = bars.low.rolling(period).min(), bars.high.rolling(period).max()
    span = ceiling - floor
    fast = 100 * (bars.close - floor) / span.where(span > 0)
    return pd.DataFrame({"Stoch K": fast, "Stoch D": sma(fast, smoothing)})


def donchian(bars: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    upper, lower = bars.high.rolling(period).max(), bars.low.rolling(period).min()
    return pd.DataFrame({"DC Lower": lower, "DC Middle": (upper + lower) / 2, "DC Upper": upper})


def choppiness(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    span = bars.high.rolling(period).max() - bars.low.rolling(period).min()
    path = true_range(bars).rolling(period).sum()
    return 100 * np.log10(path.where(path > 0) / span.where(span > 0)) / np.log10(period)


def technicals(
    bars: pd.DataFrame,
    intraday: bool = False,
    periods: Iterable[int] = (20, 50, 200),
    *,
    parameters: Mapping[str, int | float] | None = None,
):
    parameters = parameters or {}
    output = {
        f"{name} {period}": calculator(bars.close, period)
        for period in periods
        for name, calculator in (("EMA", ema), ("SMA", sma))
    }
    output.update(
        {
            "RSI": rsi(bars.close, int(parameters.get("rsi", 14))),
            "ATR": atr(bars, int(parameters.get("atr", 14))),
            "ADX": adx(bars),
            "Relative volume": relative_volume(bars.volume),
            "Choppiness": choppiness(bars),
        }
    )
    output["ATR %"] = output["ATR"] / bars.close
    if intraday:
        output["VWAP"] = vwap(bars)
    convergence = macd(
        bars.close,
        int(parameters.get("macd_fast", 12)),
        int(parameters.get("macd_slow", 26)),
        int(parameters.get("macd_signal", 9)),
    )
    bands = bollinger(
        bars.close,
        int(parameters.get("bollinger_period", 20)),
        parameters.get("bollinger_deviations", 2),
    )
    return pd.concat(
        [pd.DataFrame(output), convergence, bands, stochastic(bars), donchian(bars)], axis=1
    )
