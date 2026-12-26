import pandas as pd
import pytest

from backtest import Execution, simulate
from market import RULES, SCENARIOS, sample, signal


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_replay(scenario):
    bars = sample(scenario)
    pd.testing.assert_frame_equal(bars, sample(scenario))
    assert (bars.high >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars.low <= bars[["open", "close"]].min(axis=1)).all()


@pytest.mark.parametrize("rule", RULES)
def test_prefix_is_independent_of_future_data(rule):
    bars = sample("Volatile")
    full, _ = signal(bars, rule, 10)
    short, _ = signal(bars.iloc[:150], rule, 10)
    pd.testing.assert_series_equal(full.iloc[:150], short)


def test_rejects_bad_prices(candles):
    candles.iloc[1, candles.columns.get_loc("high")] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        simulate(candles, candles.close > 0, Execution())


def test_last_signal_has_no_fill(candles):
    entries = pd.Series(False, index=candles.index)
    entries.iloc[-1] = True
    assert simulate(candles, entries, Execution())["trades"].empty
