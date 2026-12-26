import pandas as pd
import pytest

from backtest import Execution, conditions, event_study, features, simulate


def test_next_open_conservative_intrabar_and_costs(candles):
    signal = pd.Series([True, False, False, False, False], index=candles.index)
    options = Execution(capital=1000, allocation=1, stop=0.1, target=0.1, fee=1, slippage_bps=5)
    run = simulate(candles, signal, options)
    first = run["trades"].iloc[0]
    assert first["Entry date"] == candles.index[1].isoformat()
    assert first["Entry price"] == pytest.approx(105 * 1.0005)
    assert first["Reason"] == "Stop"
    assert first["Fees"] == 2
    assert first["Quantity"] == 9
    assert (run["equity"].Cash >= 0).all()
    frictionless = simulate(
        candles,
        signal,
        Execution(capital=1000, allocation=1, stop=0.1, target=0.1, fee=0, slippage_bps=0),
    )
    assert run["metrics"]["Total return"] < frictionless["metrics"]["Total return"]


def test_gap_stop_and_causal_features(candles):
    options = Execution(capital=1000, allocation=1, stop=0.05, target=0, fee=0, slippage_bps=0)
    signal = pd.Series([False, True, False, False, False], index=candles.index)
    candles.loc[candles.index[3], ["open", "low"]] = [80, 79]
    result = simulate(candles, signal, options)
    row = result["trades"].iloc[0]
    assert row["Reason"] == "Stop gap"
    assert row["Exit price"] == 80
    baseline = features(candles)
    altered = candles.copy()
    altered.loc[candles.index[-1], "close"] *= 10
    pd.testing.assert_frame_equal(baseline.iloc[:-1], features(altered).iloc[:-1])


def test_profit_factor_with_different_position_sizes(candles):
    candles["open"] = 100
    candles["close"] = [100, 150, 80, 100, 100]
    candles["high"] = candles[["open", "close"]].max(axis=1)
    candles["low"] = candles[["open", "close"]].min(axis=1)
    entries = pd.Series([True, True, False, False, False], index=candles.index)
    execution = Execution(
        capital=1000, allocation=1, holding_days=1, stop=0, target=0, fee=0, slippage_bps=0
    )
    result = simulate(candles, entries, execution)
    assert result["trades"]["P&L"].tolist() == [500, -300]
    assert result["metrics"]["Profit factor"] == pytest.approx(500 / 300)


def test_empty_backtest_aligned_benchmark_and_event_sample(candles):
    features_frame = features(candles)
    empty = conditions(features_frame, [("RSI", ">", 100)], "AND")
    run = simulate(candles, empty, Execution(), benchmark=candles.close)
    assert run["trades"].empty
    assert run["metrics"]["Total return"] == 0
    assert run["metrics"]["Benchmark return"] == pytest.approx(104 / 101 - 1)
    pd.testing.assert_frame_equal(
        run["equity"], simulate(candles, empty, Execution(), benchmark=candles.close)["equity"]
    )
    study, sample = event_study(candles, pd.Series(True, index=candles.index))
    assert study["Events"].tolist() == [4, 0, 0, 0, 0]
    assert sample["1D"].iloc[0] == pytest.approx(100 / 101 - 1)


def test_setup_study_excludes_gaps_and_pairs_benchmark_endpoints():
    dates = pd.bdate_range("2026-03-02", periods=18, tz="America/New_York")
    close = pd.Series(range(100, 118), index=dates, dtype=float)
    missing = dates[4]
    bars = close.drop(missing).to_frame("close")
    signals = pd.Series(True, index=bars.index)
    benchmark = (close * 2).drop(dates[-1])
    summary, samples = event_study(
        bars,
        signals,
        horizons=(5, 10),
        benchmark=benchmark,
        missing_sessions=(missing.date().isoformat(),),
    )
    assert summary["Events"].tolist() == [8, 3]
    assert summary["Benchmark matches"].tolist() == [7, 2]
    assert summary["Median excess"].tolist() == pytest.approx([0, 0])
    assert samples.index.min() == dates[5]
