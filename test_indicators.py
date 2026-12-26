import math

import pandas as pd
import pytest

from indicators import atr, bollinger, ema, macd, relative_volume, rsi, sma, vwap, wilder


def test_moving_averages_require_warmup():
    close = pd.Series([1.0, 2, 3, 4, 5])
    assert math.isnan(sma(close, 3).iloc[1])
    assert sma(close, 3).iloc[2] == 2
    assert ema(close, 3).iloc[2] == 2.25
    assert ema(close, 3).iloc[4] == 4.0625
    assert ema(close, 200).isna().all()


def test_wilder_rsi_and_true_range(candles):
    smooth = wilder(pd.Series([2.0, 4, 6, 9, 0]), 3)
    assert smooth.iloc[2] == 4
    assert smooth.iloc[3] == pytest.approx(17 / 3)
    assert rsi(pd.Series([1, 2, 1, 3]), 3).iloc[-1] == 75
    assert rsi(pd.Series([1, 1, 1]), 2).iloc[-1] == 50
    # Initial TR is 6, second TR is 35, and on the third candle TR is 6.
    assert atr(candles, 2).iloc[1] == 20.5
    assert atr(candles, 2).iloc[2] == 13.25


def test_macd_bollinger_and_relative_volume():
    close = pd.Series([0.0, 1, 2, 3, 4])
    values = macd(close, fast=2, slow=3, signal=2)
    assert values.MACD.iloc[2] == pytest.approx(11 / 36)
    assert values.Signal.iloc[3] == pytest.approx((11 / 36) / 3 + (85 / 216) * 2 / 3)
    assert values.Histogram.iloc[3] == pytest.approx(values.MACD.iloc[3] - values.Signal.iloc[3])
    band = bollinger(close, 3, 2).iloc[2]
    assert band["BB Upper"] == pytest.approx(1 + 2 * (2 / 3) ** 0.5)
    assert band["BB Lower"] == pytest.approx(1 - 2 * (2 / 3) ** 0.5)
    assert relative_volume(pd.Series([10, 10, 20]), 2).iloc[-1] == 2


def test_vwap_restarts_at_session_change(candles):
    sample = candles.iloc[:2].copy()
    sample.index = pd.to_datetime(["2025-03-03 14:30Z", "2025-03-03 14:35Z"])
    sample["session"] = "Regular"
    typical = (sample.high + sample.low + sample.close) / 3
    assert vwap(sample).iloc[1] == pytest.approx(
        (typical * sample.volume).sum() / sample.volume.sum()
    )
    sample.loc[sample.index[1], "session"] = "Extended"
    assert vwap(sample).iloc[1] == pytest.approx(typical.iloc[1])
